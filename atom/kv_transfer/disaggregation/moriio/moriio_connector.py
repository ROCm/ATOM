# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""
Worker-side and scheduler-side KV cache connectors for disaggregated P/D.

Uses RDMA-based zero-copy transfers via the MoRIIO library for efficient
KV cache migration between producer (prefill) and consumer (decode) nodes.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import msgpack
import msgspec
import numpy as np
import zmq
from aiter.dist.parallel_state import get_dp_group, get_tp_group

from atom.config import Config, _is_minimax_m3_config
from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.moriio.moriio_common import (
    _MORIIO_AVAILABLE,
    MoRIIOAgentMetadata,
    MoRIIOConstants,
    get_port_offset,
)
from atom.kv_transfer.disaggregation.moriio.moriio_engine import MoRIIOWrapper
from atom.kv_transfer.disaggregation.moriio.settings import (
    DEFAULT_KV_ROLE,
    resolve_backend,
    resolve_moriio_mode,
)
from atom.kv_transfer.disaggregation.pd_admission import set_pd_admission_hooks
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    EngineId,
    KVConnectorOutput,
    KVTransferRegion,
    ReqId,
    ReqMeta,
    TransferId,
    answered_transfer_id,
    dropped_receive,
    produced_no_handoff,
    read_transfer_id,
)
from atom.kv_transfer.disaggregation.utils import (
    MAX_RDMA_CHUNK_BYTES,
    chunk_tensor_for_rdma,
)
from atom.model_engine.prefix_hash import hash_block_size_for
from atom.model_engine.sequence import Sequence
from atom.utils import (
    envs,
    get_hf_text_config,
    get_open_port,
    make_zmq_path,
    zmq_socket_ctx,
)
from atom.utils.network import get_ip
from atom.utils.selector import attn_family

if _MORIIO_AVAILABLE:
    from mori.io import (
        BackendType,
        IOEngine,
        IOEngineConfig,
        PollCqMode,
        RdmaBackendConfig,
    )

logger = logging.getLogger("atom")


def _read_source(transfer_id: TransferId) -> tuple[int, float]:
    """The request a MoRIIO producer's transfer id names, and the time
    (`time.time()`) until which a consumer may start to take its source, infinite if
    it is kept until released. The producer holds a push to that time and the
    consumer a read, which the producer does not see."""
    req_id, _, take_by = str(transfer_id).partition(".")
    return int(req_id), float(take_by or "inf")


# Bytes the verify digests widen to int64 at a time. The digests' memory is
# bounded by this, not by the request: a whole-request widening (8 bytes a
# byte, and as many weights) ran a C192 decode rank out of memory.
_DIGEST_CHUNK = 1 << 22  # 4 MiB a slice, 32 MiB once widened
# A device's weights, `position % 65521 + 1` from position 0, one period past a
# slice: a slice starting anywhere reads its weights as a window of them.
_DIGEST_WEIGHTS: dict[Any, Any] = {}


def _weighted_sum(flat: Any, offset: int = 0) -> Any:
    """sum(byte * (position % 65521 + 1)) of the uint8 tensor ``flat``, whose
    first byte sits at ``position = offset`` of the row being digested, as a
    0-d int64 tensor on its device (no host sync). Sliced, so its scratch is
    bounded by `_DIGEST_CHUNK`; exact, as the sum stays far inside int64."""
    import torch

    device = flat.device
    base = _DIGEST_WEIGHTS.get(device)
    if base is None:
        base = (
            torch.arange(_DIGEST_CHUNK + 65520, dtype=torch.int64, device=device)
            % 65521
            + 1
        )
        _DIGEST_WEIGHTS[device] = base
    total = torch.zeros((), dtype=torch.int64, device=device)
    for lo in range(0, flat.numel(), _DIGEST_CHUNK):
        part = flat[lo : lo + _DIGEST_CHUNK]
        start = (offset + lo) % 65521
        total += torch.sum(part.to(torch.int64) * base[start : start + part.numel()])
    return total


def _select_sum(view: Any, ids: Any) -> Any:
    """`_weighted_sum` of ``view.index_select(0, ids)`` read as bytes, without
    selecting more than ~`_DIGEST_CHUNK` bytes of rows at a time."""
    import torch

    if ids.numel() == 0:
        return torch.zeros((), dtype=torch.int64, device=view.device)
    row_bytes = max(view[0].numel() * view.element_size(), 1)
    group = max(1, _DIGEST_CHUNK // row_bytes)
    total = torch.zeros((), dtype=torch.int64, device=view.device)
    for g in range(0, ids.numel(), group):
        part = view.index_select(0, ids[g : g + group]).reshape(-1).view(torch.uint8)
        total += _weighted_sum(part, g * row_bytes)
    return total


# ===================================================================
# MoRIIOConnector — worker-side connector (runs inside each TP rank)
# ===================================================================


class MoRIIOConnector(KVConnectorBase):
    """Worker-side KV cache connector for disaggregated P/D inference.

    Each tensor-parallel worker instantiates one ``MoRIIOConnector``.  It is
    responsible for:

    1. Registering local KV cache tensors for RDMA access.
    2. Performing handshakes with remote engines to exchange memory metadata.
    3. Moving KV cache blocks from the producer to the consumer, in one of two
       modes chosen by the consumer's ``moriio_mode``:

       - ``read`` (default): the consumer pulls the KV with RDMA reads.
       - ``write``: the consumer sends the producer its block ids and the
         producer pushes the KV with RDMA writes, then reports back.

    4. Tracking transfer completion and notifying the peer when done.
    5. Periodically pinging the proxy for service discovery.
    """

    _write_protocol_name: str = "RDMA"

    def __init__(self, config: Config) -> None:
        self.tp_rank = get_tp_group().rank_in_group
        self.dp_rank = get_dp_group().rank_in_group
        self.tp_size = get_tp_group().world_size
        self.dp_size = get_dp_group().world_size

        kv_transfer_config = config.kv_transfer_config
        self.local_ip = get_ip()

        self.is_producer = (
            kv_transfer_config.get("kv_role", DEFAULT_KV_ROLE) == "kv_producer"
        )
        # Sets `state_transfer_slots` (the runner, after sizing the pools).
        self._config = config
        self.transfer_mode = resolve_moriio_mode(kv_transfer_config)
        if (
            self.transfer_mode == "write"
            and not self.is_producer
            and envs.ATOM_PD_FAILED_WRITE_HOLD_S <= 0
        ):
            raise ValueError(
                "MoRIIO write mode needs ATOM_PD_FAILED_WRITE_HOLD_S > 0: a push "
                "started just before its deadline could land in freed blocks"
            )
        self.http_port = kv_transfer_config.get("http_port", 8000)
        self.request_address = f"{self.local_ip}:{self.http_port}"
        self.base_handshake_port = kv_transfer_config.get(
            "handshake_port", MoRIIOConstants.DEFAULT_HANDSHAKE_PORT
        )

        # Compute unique side-channel port for this (dp, tp) rank
        handshake_port = self.base_handshake_port
        # tp_size must be passed: it strides the DP ranks apart, and the
        # default of 1 would put every DP rank on the same port set.
        self.side_channel_port = handshake_port + get_port_offset(
            self.dp_rank, self.tp_rank, self.tp_size
        )
        self.engine_id = f"{self.local_ip}:{handshake_port}"

        # Remote metadata caches
        self.layer_name_to_remote_kv_cache_metadata: dict[str, dict[str, list[Any]]] = (
            {}
        )
        self.remote_moriio_metadata: dict[EngineId, MoRIIOAgentMetadata] = {}
        self.kv_caches_base_addr: dict[EngineId, list[int]] = {}

        # RDMA engine and wrapper. The key is unique per process: MoRI keeps
        # the queue pairs it built for a key, so a peer restarted under the
        # same key could not be reached again.
        self.moriio_engine = IOEngine(
            f"atom:ip:{self.local_ip}+tp:{self.tp_rank}+dp:{self.dp_rank}"
            f"+{uuid.uuid4().hex[:8]}",
            IOEngineConfig(host=str(self.local_ip), port=0),
        )
        self.moriio_wrapper = MoRIIOWrapper(moriio_engine=self.moriio_engine)
        self._create_backend(kv_transfer_config)

        # Per-layer local metadata (populated in register_kv_caches)
        self.layer_name_to_local_kv_cache_metadata: dict[str, list[bytes]] = {}
        self.local_kv_cache_metadata: list[bytes] = []
        self.remote_kv_cache_metadata: list[bytes] = []
        self.kv_cache_shape: tuple[int, ...] | None = None
        self.kv_caches: dict[str, Any] | None = None
        self.kv_cache_block_size: int = config.kv_cache_block_size
        self.blocks_per_chunk: int | None = None
        self.num_k_chunks: int = 0

        # Per-request state (`KVCacheTensor.per_request_state`), addressed by
        # state slot rather than block: name -> (descriptor, bytes per slot,
        # tensor). Never part of the block layout above.
        self._state_tensors: dict[str, tuple[bytes, int, Any]] = {}
        self._num_state_slots = 0
        self._built_state_sessions: dict[str, list[tuple[Any, int]]] = {}
        # Producer: slots from here up are transfer slots, and each staged
        # transfer's event after the copy that filled its slot.
        self._first_transfer_slot = 0
        self._has_transfer_slots = False
        self._staged_sources: dict[TransferId, Any] = {}

        # Session cache: remote_engine_id -> list[session]
        self._built_sessions: defaultdict[str, list] = defaultdict(list)

        # Handshake management
        self.zmq_context = zmq.Context()
        self._handshake_lock = threading.RLock()
        self._handshake_timeout_s = envs.ATOM_MORIIO_HANDSHAKE_TIMEOUT_S
        self._remote_agents: dict[EngineId, set[str]] = {}
        # Read mode: the handshake with each producer DP rank and the server it was
        # begun for, and the requests waiting on one with their deadlines.
        self._read_handshakes: dict[EngineId, tuple[str, Future[set[str]]]] = {}
        self._awaiting_handshake: dict[ReqId, tuple[float, ReqMeta]] = {}
        # Those whose handshake ended, whether it was begun for the server that
        # answered them, and its error.
        self._ready_requests: queue.Queue[
            tuple[ReqId, ReqMeta, bool, BaseException | None]
        ] = queue.Queue()
        # The server each peer was at our last handshake with it ("" for one of an
        # older version), and those that a later handshake found replaced.
        self._peer_servers: dict[EngineId, str] = {}
        self._replaced_servers: set[str] = set()
        # MoRIIO is not guaranteed to be thread-safe, limit to 1 worker.
        self._handshake_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="atom-moriio-handshake-initiator",
        )
        # Sessions `_forget_peer_sessions` took off a dropped peer or one we shook
        # hands with again; kept alive for transfers still posted on them.
        self._retired_sessions: list[Any] = []

        # In-flight receive transfers
        self._recving_transfers: defaultdict[ReqId, list] = defaultdict(list)
        self._recving_transfers_callback_addr: dict[
            ReqId, tuple[str, str, EngineId]
        ] = {}

        # Opt-in correctness probe. A transfer that reports success only says
        # the RDMA verbs retired, not that every layer's KV arrived, and decode
        # cannot tell the difference -- it just attends over whatever is in the
        # block and degenerates. Digesting each layer's destination before and
        # after the transfer turns that silent case into a log line.
        self._verify_kv = envs.ATOM_MORIIO_VERIFY
        self._verify_before: dict[ReqId, dict[str, int]] = {}
        self._verify_rows: dict[ReqId, Any] = {}
        self._verify_state_before: dict[ReqId, tuple[int, dict[str, int]]] = {}
        # The prefix rows a push skips, digested before it.
        self._verify_kept: dict[ReqId, tuple[Any, dict[str, int]]] = {}
        self._write_state_digests: dict[ReqId, dict[str, int]] = {}
        self._logged_layout = False

        # Requests rejected before a single transfer was issued. They have no
        # status to poll, so get_finished has to report them from here.
        self._failed_before_read: set[ReqId] = set()

        # Serial WRITE mode, producer side. The listener thread refuses requests
        # whose source this producer does not keep and queues the others; the
        # worker thread, which owns every RDMA call, drains them, waits out each
        # consumer's handshake, and tracks the writes in flight.
        self._write_requests: queue.Queue[dict[str, Any]] = queue.Queue()
        self._pending_writes: list[tuple[dict[str, Any], float]] = []
        self._write_handshakes: dict[EngineId, Future[set[str]]] = {}
        self._sending_writes: dict[int, tuple[list[Any], dict[str, Any]]] = {}
        # Transfers asked for: None while queued or pushing, else when the push
        # was reported (monotonic). The source blocks go once it is, so a
        # second ask for the same transfer must not push again.
        self._write_ids: dict[int, float | None] = {}
        self._finished_writes: deque[tuple[float, int]] = deque()

        # Serial WRITE mode, consumer side: requests waiting on the producer's
        # report with the push deadline each one sent, and the reports the
        # listener thread has collected.
        self._awaiting_write: dict[ReqId, tuple[float, ReqMeta]] = {}
        self._write_reports: dict[ReqId, bool] = {}
        self._write_reports_lock = threading.Lock()
        self._write_timeout_s = envs.ATOM_MORIIO_WRITE_TIMEOUT_S

        # Failed receives, held until the given time before they are reported.
        self._held_failures: dict[ReqId, float] = {}

        # Completed send-side transfers, added by the listener thread and by
        # _finish_write, so swapped out under the lock.
        self.done_sending: set[int] = set()
        self._done_sending_lock = threading.Lock()
        self._server_id = config.parallel_config.server_instance_id

        # Transfer ID mapping (worker side)
        self.request_id_to_transfer_id: dict[ReqId, TransferId] = {}

        # Region mode (backends whose storage is only fully described by their
        # KVTransferTensors, e.g. DeepSeek-V4, MiniMax-M3). None until registered.
        self._regions: list[_Region] | None = None
        self._region_sessions: dict[EngineId, dict[tuple[int, int, int], Any]] = {}

    def _create_backend(self, kv_transfer_config: dict) -> None:
        qp_per_transfer = kv_transfer_config.get("qp_per_transfer", 4)
        post_batch_size = kv_transfer_config.get("post_batch_size", -1)
        num_worker_threads = kv_transfer_config.get("num_worker_threads", 4)
        poll_mode = PollCqMode.POLLING
        enable_notification = kv_transfer_config.get("enable_notification", False)

        rdma_cfg = RdmaBackendConfig(
            qp_per_transfer,
            post_batch_size,
            num_worker_threads,
            poll_mode,
            enable_notification,
        )
        rdma_cfg.max_send_wr = kv_transfer_config.get("max_send_wr", 0)
        rdma_cfg.max_cqe_num = kv_transfer_config.get("max_cqe_num", 0)
        rdma_cfg.max_msg_sge = kv_transfer_config.get("max_msg_sge", 0)
        logger.info(
            "RdmaBackendConfig: qp_per_transfer=%d, workers=%d, "
            "poll_mode=%s, notification=%s, transfer_mode=%s",
            qp_per_transfer,
            num_worker_threads,
            poll_mode.name,
            enable_notification,
            self.transfer_mode,
        )
        self.moriio_wrapper.set_backend_type(BackendType.RDMA, rdma_cfg)

    def register_kv_caches(
        self,
        kv_caches: dict[str, Any],
        transfer_tensors: Any = None,
        num_blocks: int | None = None,
    ) -> None:
        """Register all KV cache tensors for RDMA and start the handshake listener.

        Must be called after model loading and KV cache allocation, before any
        transfers can occur.

        Each K (and V, when present) tensor is split into block-aligned
        chunks of < 2 GiB via :func:`chunk_tensor_for_rdma` and each
        chunk is registered independently with ``ibv_reg_mr``.  Per-layer
        metadata list layout:
        ``[k_chunk0, k_chunk1, ..., v_chunk0, v_chunk1, ...]``.
        ``self.num_k_chunks`` marks the K/V boundary.

        A backend with no per-layer block caches (DeepSeek-V4) publishes its
        storage only as ``transfer_tensors`` regions, and an MHA pool whose PAGE
        regions reach beyond its K and V (MiniMax-M3's fp8 scales and indexer
        keys) would lose the rest on the per-layer path; both are registered as
        regions instead, see :meth:`_register_regions`. An
        MLA or per-request-state pool with such a region is refused, see
        :func:`_moves_as_regions`.
        """
        self.kv_caches = kv_caches
        if _moves_as_regions(kv_caches, transfer_tensors):
            self._start_handshake_listener(self._register_regions(transfer_tensors))
            return
        cache_tensor = None

        for layer_name, kv_cache in kv_caches.items():
            if kv_cache.per_request_state:
                self._register_state(layer_name, kv_cache)
                continue
            cache_tensor = kv_cache.k_cache
            v_cache = kv_cache.v_cache
            is_mla = v_cache is None

            if self.kv_cache_shape is None:
                self.kv_cache_shape = cache_tensor.shape

            device_id = (
                cache_tensor.device.index
                if cache_tensor.device.index is not None
                else -1
            )

            # MLA: dim 0 = num_blocks * block_size tokens, so block_size_in_dim0
            # equals the KV cache block_size (typically 16).
            # Non-MLA: dim 0 = num_blocks directly, so 1.
            bsd0 = self.kv_cache_block_size if is_mla else 1
            k_chunks, bpc = chunk_tensor_for_rdma(cache_tensor, bsd0)

            if self.blocks_per_chunk is None:
                self.blocks_per_chunk = bpc

            meta_list: list[bytes] = []
            for ptr, size in k_chunks:
                meta_list.append(
                    self.moriio_wrapper.register_local_buffer(ptr, size, device_id)
                )
            self.num_k_chunks = len(k_chunks)

            if not is_mla:
                v_device_id = (
                    v_cache.device.index if v_cache.device.index is not None else -1
                )
                v_chunks, _ = chunk_tensor_for_rdma(v_cache, 1)
                for ptr, size in v_chunks:
                    meta_list.append(
                        self.moriio_wrapper.register_local_buffer(
                            ptr, size, v_device_id
                        )
                    )

            self.layer_name_to_local_kv_cache_metadata[layer_name] = meta_list

        logger.info(
            "RDMA chunked registration: %d K chunks + %d V chunks, " "%d blocks/chunk",
            self.num_k_chunks,
            len(meta_list) - self.num_k_chunks,
            self.blocks_per_chunk,
        )
        if self._state_tensors:
            self._locate_transfer_slots()
            if not self.is_producer and self.transfer_mode == "read":
                raise NotImplementedError(
                    "moriio read mode moves block-addressed KV only, and this "
                    f"model keeps per-request state in {len(self._state_tensors)} "
                    "tensors; use moriio_mode=write"
                )
            logger.info(
                "Registered %d per-request state tensors for RDMA: %d slots, "
                "%d bytes per slot",
                len(self._state_tensors),
                self._num_state_slots,
                sum(slot_bytes for _, slot_bytes, _ in self._state_tensors.values()),
            )

        # The same layout test the transfers use. It also refuses layers shaped
        # unlike the first, so a mixed pool fails here rather than per request.
        is_mla, _per_block_bytes = self._kv_layout()
        self.block_len = self.kv_cache_block_size
        if is_mla:
            self.num_blocks = cache_tensor.shape[0] // self.block_len
        else:
            self.num_blocks = cache_tensor.shape[0]
        state = self._state_tensors
        metadata = MoRIIOAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.moriio_wrapper.get_agent_metadata(),
            kv_caches_base_addr=None,
            num_blocks=self.num_blocks,
            block_len=self.block_len,
            attn_backend_name="aiter",
            state_descs={n: d for n, (d, _, _) in state.items()} or None,
            state_slot_bytes={n: b for n, (_, b, _) in state.items()} or None,
            num_state_slots=self._num_state_slots,
            server_id=self._server_id,
        )
        self._start_handshake_listener(metadata)

    def _start_handshake_listener(self, metadata: MoRIIOAgentMetadata) -> None:
        ready_event = threading.Event()
        self._handshake_listener_thread = threading.Thread(
            target=self._handshake_listener,
            args=(
                metadata,
                ready_event,
                self.side_channel_port,
                self.tp_rank,
                self.dp_rank,
                self.layer_name_to_local_kv_cache_metadata,
            ),
            daemon=True,
            name="moriio-handshake-listener",
        )
        self._handshake_listener_thread.start()

    def _register_regions(self, transfer_tensors: Any) -> MoRIIOAgentMetadata:
        """Register a backend's PAGE and full-SLOT regions for RDMA.

        PAGE regions (``transfer_tensors.pages``) are indexed forward by
        scheduler block. Full per-request SLOT regions (``swa_block_regions``)
        are indexed by state slot and may be reverse-indexed. Each region is
        cut into unit-aligned chunks under the ``ibv_reg_mr`` limit, so no unit
        straddles two registrations. The compressor-only staging pool is not
        registered: a full SLOT already carries the compressor state.
        """
        tt = transfer_tensors
        if tt is None or not tt.block_regions:
            raise ValueError(
                "MoRIIO: the attention backend registered neither per-layer KV "
                "caches nor transfer regions, so there is nothing to transfer"
            )
        if not self.is_producer and self.transfer_mode != "write":
            raise NotImplementedError(
                "MoRIIO transfer regions are only moved in write mode; set "
                "moriio_mode=write (or ATOM_MORIIO_MODE=write) on the consumer"
            )
        if tt.slot_regions or self._verify_kv:
            raise NotImplementedError(
                "MoRIIO region mode moves PAGE and full SLOT regions only, "
                "without ATOM_MORIIO_VERIFY"
            )

        regions = [
            _Region.of(f"page.{i}.{p.region.semantic_role}", "page", p.region)
            for i, p in enumerate(tt.pages)
        ] + [
            _Region.of(f"slot.{i}.{r.semantic_role}", "slot", r)
            for i, r in enumerate(tt.swa_block_regions)
        ]
        device_id = tt.pages[0].view.device.index
        local_meta: dict[str, list[bytes]] = {}
        for region in regions:
            local_meta[region.name] = [
                self.moriio_wrapper.register_local_buffer(ptr, size, device_id)
                for ptr, size in region.chunks()
            ]

        self._regions = regions
        self.layer_name_to_local_kv_cache_metadata = local_meta
        logger.info(
            "RDMA region registration: %d PAGE + %d SLOT regions, %d chunks",
            len(tt.pages),
            len(tt.swa_block_regions),
            sum(len(meta) for meta in local_meta.values()),
        )
        return MoRIIOAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.moriio_wrapper.get_agent_metadata(),
            region_layout=json.dumps([r.layout() for r in regions]),
            server_id=self._server_id,
        )

    def _remote_regions(
        self,
        engine_id: EngineId,
        local: list[_Region],
        remote_meta: MoRIIOAgentMetadata,
    ) -> list[_Region]:
        """The peer's regions, checked against ``local``."""
        if not remote_meta.region_layout:
            raise ValueError(
                f"{engine_id} registered per-layer KV caches but this rank "
                "registered transfer regions; P and D must run the same model"
            )
        remote = [_Region.from_layout(e) for e in json.loads(remote_meta.region_layout)]
        if [r.shape() for r in remote] != [r.shape() for r in local]:
            raise ValueError(
                f"transfer regions differ from {engine_id}: local "
                f"{[r.layout() for r in local]} vs remote {remote_meta.region_layout}"
            )
        return remote

    def _region_session(
        self, engine_id: EngineId, region_idx: int, local_chunk: int, remote_chunk: int
    ) -> Any:
        """The session for one (local chunk, remote chunk) pair, built on use."""
        sessions = self._region_sessions.setdefault(engine_id, {})
        key = (region_idx, local_chunk, remote_chunk)
        session = sessions.get(key)
        if session is None:
            name = self._regions[region_idx].name
            local_metas = self.layer_name_to_local_kv_cache_metadata[name]
            remote_layers = self.layer_name_to_remote_kv_cache_metadata[engine_id]
            if name not in remote_layers:
                raise ValueError(
                    f"region {name}: {engine_id} did not advertise RDMA region "
                    "descriptors; both ends must run the same backend and model"
                )
            remote_metas = remote_layers[name]
            if local_metas == remote_metas:
                raise ValueError(
                    f"region {name}: {engine_id} advertised descriptors "
                    "byte-identical to ours"
                )
            unpack = self.moriio_wrapper.get_unpack_memory_metadata
            session = self.moriio_wrapper.build_session(
                unpack(local_metas[local_chunk]), unpack(remote_metas[remote_chunk])
            )
            sessions[key] = session
        return session

    def _region_plan(
        self, request: dict[str, Any], engine_id: EngineId
    ) -> list[tuple[Any, list[int], list[int], list[int]]]:
        """Every ``(session, local_offs, remote_offs, sizes)`` batch of a push."""
        dst = [int(b) for b in request["dst_block_ids"]]
        src = [int(b) for b in request["src_block_ids"]]
        src_slot = int(request.get("src_slot_index", -1))
        dst_slot = int(request.get("dst_slot_index", -1))
        remote = self._remote_regions(
            engine_id, self._regions, self.remote_moriio_metadata[engine_id]
        )
        plan: list[tuple[Any, list[int], list[int], list[int]]] = []
        for ri, (local, peer) in enumerate(zip(self._regions, remote)):
            if local.kind == "page":
                pairs = list(zip(src, dst))
            else:
                pairs = [(src_slot, dst_slot)]
            groups: dict[tuple[int, int], tuple[list[int], list[int], list[int]]] = {}
            for su, du in pairs:
                lc, lo = local.locate(su)
                rc, ro = peer.locate(du)
                group = groups.setdefault((lc, rc), ([], [], []))
                group[0].append(lo)
                group[1].append(ro)
                group[2].append(local.unit)
            for (lc, rc), (l_offs, r_offs, sizes) in groups.items():
                l_offs, r_offs, sizes = self.merge_contiguous_blocks(
                    l_offs, r_offs, sizes
                )
                plan.append(
                    (self._region_session(engine_id, ri, lc, rc), l_offs, r_offs, sizes)
                )
        return plan

    def _write_regions(self, request: dict[str, Any], engine_id: EngineId) -> list[Any]:
        """Push a request's PAGE blocks and SLOT units; return the statuses."""
        plan = self._region_plan(request, engine_id)
        statuses: list[Any] = []
        try:
            for session, l_offs, r_offs, sizes in plan:
                statuses.append(
                    self.moriio_wrapper.write_remote_data_status(
                        sizes, l_offs, r_offs, session
                    )
                )
        except Exception:
            if not statuses:
                raise
            # The queued write has to settle before the source blocks are released.
            logger.exception(
                "transfer %s: could not post every write", request["transfer_id"]
            )
            statuses.append(_POST_FAILED)
        return statuses

    def _register_state(self, layer_name: str, kv_cache: Any) -> None:
        """Register one layer's per-request state, one slot per dim-0 row.

        The KDA forward binds its conv state as ``k_cache`` and its SSM state as
        ``v_cache``, each ``(num_slots, ...)`` and contiguous, so a slot is one
        run of ``stride(0)`` elements and moves as a single write.
        """
        if any(
            getattr(kv_cache, name, None) is not None
            for name in ("replay_buf_k", "replay_buf_u", "replay_buf_g")
        ):
            # Under ReplaySSM the records and the cursor are part of the state,
            # and this connector moves neither.
            raise NotImplementedError(
                f"{layer_name}: ReplaySSM record buffers are per-request state "
                "MoRIIO does not move; serve P/D with ATOM_ENABLE_REPLAYSSM=0"
            )
        for part, tensor in (("k", kv_cache.k_cache), ("v", kv_cache.v_cache)):
            if tensor is None or tensor.numel() == 0:
                continue
            name = f"{layer_name}.{part}"
            if not tensor.is_contiguous():
                raise ValueError(
                    f"{name}: state shaped {tuple(tensor.shape)} with strides "
                    f"{tensor.stride()} is not one run of bytes per slot"
                )
            num_slots = tensor.shape[0]
            if self._num_state_slots not in (0, num_slots):
                raise ValueError(
                    f"{name} has {num_slots} slots, the state registered before "
                    f"it {self._num_state_slots}"
                )
            slot_bytes = tensor.stride(0) * tensor.element_size()
            if num_slots * slot_bytes > MAX_RDMA_CHUNK_BYTES:
                raise ValueError(
                    f"{name}: {num_slots} slots of {slot_bytes} bytes exceed one "
                    "RDMA registration"
                )
            device_id = tensor.device.index if tensor.device.index is not None else -1
            desc = self.moriio_wrapper.register_local_buffer(
                tensor.data_ptr(), num_slots * slot_bytes, device_id
            )
            self._num_state_slots = num_slots
            self._state_tensors[name] = (desc, slot_bytes, tensor)

    @staticmethod
    def _engine_name_with_dp(engine_name: str, dp_rank: int) -> str:
        """Build a unique engine identifier that includes the DP rank."""
        return f"{engine_name}_dp{dp_rank}"

    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        """Start moving the KV of every pending receive request.

        Called by the worker process each step. In read mode, a request whose
        producer rank has not been handshaken yet waits on a background
        handshake, and ``get_finished`` issues its reads.
        """
        if self.is_producer:
            if self._has_transfer_slots:
                for transfer_id in metadata.expired_sends:
                    self._staged_sources.pop(int(transfer_id), None)
            return

        if metadata is not None and metadata.reqs_to_recv:
            logger.debug("Starting KV load for %d requests", len(metadata.reqs_to_recv))

        self.request_id_to_transfer_id = metadata.request_id_to_transfer_id
        self._release_dropped_receives(metadata)

        if self.transfer_mode == "write":
            for req_id, meta in metadata.reqs_to_recv.items():
                self._request_write(req_id, meta)
            return

        for req_id, meta in metadata.reqs_to_recv.items():
            remote_engine_id = f"{meta.remote_host}:{meta.remote_handshake_port}"
            meta.remote_engine_id = remote_engine_id
            # _remote_agents is keyed by the dp-suffixed id.
            peer = self._engine_name_with_dp(
                remote_engine_id, int(meta.remote_dp_rank or 0)
            )
            _, server_id = read_transfer_id(meta.transfer_id)
            with self._handshake_lock:
                known = peer in self._remote_agents
            other = known and not self._is_server(peer, server_id)
            if other and server_id not in self._replaced_servers:
                # The answer or our handshake is from before a restart, and no later
                # handshake has shown that it is the answer: ask.
                self._forget_peer(peer)
                known = False
            if known:
                self._issue_read_for_req(req_id, meta)
                continue
            # Not waited for here: this runs on the worker's busy loop.
            self._awaiting_handshake[req_id] = (
                time.monotonic() + self._handshake_timeout_s,
                meta,
            )
            self._initiate_background_handshake(req_id, remote_engine_id, meta)

    def _locate_transfer_slots(self) -> None:
        """A producer's transfer slots are the top `state_transfer_slots` of its
        state pool; a push from one waits for its copy (`note_state_stages`)."""
        transfer_slots = self._config.state_transfer_slots
        self._first_transfer_slot = self._num_state_slots - transfer_slots
        self._has_transfer_slots = transfer_slots > 0
        if self._has_transfer_slots:
            # Main's `get_finished` otherwise; the runner calls it by name.
            self.get_finished = self._get_finished_forgetting_stages

    def _get_finished_forgetting_stages(self) -> KVConnectorOutput:
        """`get_finished`, then forget the staged copy of every send it released:
        a push that finished, or a consumer that failed before asking. One that
        expired unasked is forgotten in `start_load_kv`."""
        output = type(self).get_finished(self)
        for transfer_id in output.finished_sending:
            self._staged_sources.pop(int(transfer_id), None)
        return output

    def note_state_stages(self, stages: dict) -> None:
        """Mark the transfers whose state the runner just copied to a transfer slot.

        The copies were enqueued on this stream before this call; a push reads
        the slot only once the event recorded after them has fired.
        """
        import torch

        landed = torch.cuda.Event()
        landed.record()
        for transfer_id in stages:
            self._staged_sources[int(transfer_id)] = landed

    def _state_source_ready(self, request: dict[str, Any]) -> bool:
        """Whether the push may read its state slot: a live slot at once, a
        transfer slot once the copy that filled it has landed."""
        if int(request.get("src_slot_index", -1)) < self._first_transfer_slot:
            return True
        landed = self._staged_sources.get(int(request["transfer_id"]))
        return landed is not None and landed.query()

    def _issue_ready_reads(self) -> None:
        """Issue the reads whose handshake finished; fail those that cannot start."""
        while True:
            try:
                req_id, meta, own, error = self._ready_requests.get_nowait()
            except queue.Empty:
                break
            # Gone if it already timed out below.
            waiting = self._awaiting_handshake.pop(req_id, None)
            if waiting is None:
                continue
            if own and error is not None:
                logger.error(
                    "req %s: handshake with %s failed (%s); failing it",
                    req_id,
                    meta.remote_engine_id,
                    error,
                )
                self._fail_before_transfer(req_id, meta)
                continue
            peer = self._engine_name_with_dp(meta.remote_engine_id, meta.remote_dp_rank)
            _, server_id = read_transfer_id(meta.transfer_id)
            with self._handshake_lock:
                # One begun for another server says nothing of this request's, unless
                # it found that one or that one is known to be gone.
                known = peer in self._remote_agents and (
                    own
                    or self._is_server(peer, server_id)
                    or server_id in self._replaced_servers
                )
            if not known:
                # Also if a request another prefill answered dropped it since: wait
                # for the next one, no longer than before.
                self._awaiting_handshake[req_id] = waiting
                self._initiate_background_handshake(req_id, meta.remote_engine_id, meta)
                continue
            self._issue_read_for_req(req_id, meta)

        now = time.monotonic()
        for req_id, (deadline, meta) in list(self._awaiting_handshake.items()):
            if now >= deadline:
                logger.error(
                    "req %s: no handshake with its producer after %.0fs; failing it",
                    req_id,
                    self._handshake_timeout_s,
                )
                del self._awaiting_handshake[req_id]
                self._fail_before_transfer(req_id, meta)

    def _issue_read_for_req(self, req_id: str, meta: ReqMeta) -> None:
        """Issue RDMA reads for a single request."""
        logger.debug(
            "Issuing RDMA read for req %s from engine %s (tp_rank=%d, remote_dp_rank=%d)",
            req_id,
            meta.remote_engine_id,
            self.tp_rank,
            meta.remote_dp_rank,
        )
        if self._rejects_transfer_subset(req_id, meta):
            self._fail_before_transfer(req_id, meta)
            return
        peer = self._engine_name_with_dp(meta.remote_engine_id, meta.remote_dp_rank)
        _, server_id = read_transfer_id(meta.transfer_id)
        # A handshake that ends meanwhile, on its own thread, publishes under this
        # lock too: the server asked about here is the one read from.
        with self._handshake_lock:
            if self._is_server(peer, server_id):
                self._post_read(req_id, meta)
                return
        logger.error(
            "req %s: the server now at %s is not the one that answered it; failing it",
            req_id,
            meta.remote_engine_id,
        )
        self._fail_before_transfer(req_id, meta)

    def _post_read(self, req_id: str, meta: ReqMeta) -> None:
        try:
            _, take_by = _read_source(read_transfer_id(meta.transfer_id)[0])
            if time.time() > take_by:
                raise TimeoutError(
                    "its producer stopped keeping the KV for it "
                    "(ATOM_PD_SEND_TIMEOUT_S on the prefill)"
                )
            self._read_blocks(
                request_id=req_id,
                dst_engine_id=meta.remote_engine_id,
                local_block_ids=meta.local_block_ids,
                remote_block_ids=meta.remote_block_ids,
                remote_host=meta.remote_host,
                remote_handshake_port=meta.remote_handshake_port,
                remote_dp_rank=meta.remote_dp_rank,
                remote_tp_size=int(meta.tp_size or 0),
            )
        except Exception:
            # This runs on the worker's busy_loop, so letting this escape
            # takes down the rank and with it every other request on it.
            logger.exception("req %s: could not read KV", req_id)
            with self.moriio_wrapper.lock:
                posted = self._recving_transfers.get(req_id)
                if posted:
                    # Failed once the reads already posted have settled.
                    posted.append(_POST_FAILED)
            if not posted:
                self._fail_before_transfer(req_id, meta)

    def _is_server(self, peer: EngineId, server_id: str) -> bool:
        """Whether ``peer`` was ``server_id`` at our last handshake with it. Not when
        that was dropped (`_forget_peer`) just as it ended, before its agent was
        noted. A prefill cannot refuse a read; one over a handshake of before its
        restart fails by itself, as its connection ended with that prefill."""
        known = self.remote_moriio_metadata.get(peer)
        return known is not None and known.server_id == server_id

    def _fail_before_transfer(self, req_id: ReqId, meta: ReqMeta) -> None:
        """Fail a receive that moved nothing, and let the producer release it."""
        self._failed_before_read.add(req_id)
        self._notify_producer(req_id, meta)

    def _release_dropped_receives(self, metadata: ConnectorMetadata) -> None:
        """Let each producer release a receive the scheduler ended before
        allocating it. Nothing is reported failed: the scheduler has finished the
        request already."""
        for req_id, meta in metadata.reqs_to_release.items():
            self._notify_producer(req_id, meta)

    def _notify_producer(self, req_id: ReqId, meta: ReqMeta) -> None:
        """Best-effort done-notify; the producer holds the source blocks until it
        hears back or they expire (`MoRIIOConnectorScheduler.
        process_pd_completions`). Repeats are harmless."""
        try:
            port = int(meta.remote_handshake_port) + get_port_offset(
                meta.remote_dp_rank,
                self.tp_rank,
                int(meta.tp_size or 0) or self.tp_size,
            )
            self.moriio_wrapper.send_notify(
                self.request_id_to_transfer_id.get(req_id, meta.transfer_id),
                meta.remote_host,
                port,
            )
        except Exception:
            logger.warning(
                "req %s: could not tell the producer to release its blocks",
                req_id,
                exc_info=True,
            )

    def _rejects_write_request(
        self,
        req_id: ReqId,
        src_slot: int,
        dst_slot: int,
        raw_remote_tp: int,
    ) -> bool:
        """Whether this consumer refuses the write request before sending it."""
        if self._regions is not None:
            remote_tp_size = raw_remote_tp or self.tp_size
            has_slots = any(r.kind == "slot" for r in self._regions)
            if remote_tp_size != self.tp_size or (
                has_slots and (src_slot < 0 or dst_slot < 0)
            ):
                logger.error(
                    "req %s: region transfer needs equal TP (producer %d, "
                    "consumer %d) and a state slot on both ends (src=%d, dst=%d)",
                    req_id,
                    remote_tp_size,
                    self.tp_size,
                    src_slot,
                    dst_slot,
                )
                return True
        elif self._state_tensors and (src_slot < 0 or dst_slot < 0):
            # The KV alone would land, and decode would resume the recurrent
            # state from whatever its slot last held.
            logger.error(
                "req %s: this model keeps per-request state, but the transfer "
                "names state slot %d -> %d; refusing to move the KV without it",
                req_id,
                src_slot,
                dst_slot,
            )
            return True
        return False

    def _record_write_verify(
        self, req_id: ReqId, dst: list[int], dst_slot: int
    ) -> None:
        first_layer = next(iter(self.layer_name_to_local_kv_cache_metadata))
        is_mla = self.kv_caches[first_layer].v_cache is None
        rows = self._verify_rows_for(dst, is_mla)
        self._verify_rows[req_id] = rows
        self._verify_before[req_id] = self._verify_digest(rows)
        if self._state_tensors:
            self._verify_state_before[req_id] = (
                dst_slot,
                self._state_digest(dst_slot),
            )

    def _note_kept_prefix(self, req_id: ReqId, kept_ids: list[int]) -> None:
        """Under verify, digest the prefix blocks a push skips, so that a write
        into them is caught (`_verify_kept_prefix`)."""
        if kept_ids:
            is_mla, _per_block_bytes = self._kv_layout()
            rows = self._verify_rows_for(kept_ids, is_mla)
            self._verify_kept[req_id] = (rows, self._verify_digest(rows))

    def _discard_write_verify(self, req_id: ReqId) -> None:
        self._verify_rows.pop(req_id, None)
        self._verify_before.pop(req_id, None)
        self._verify_kept.pop(req_id, None)
        self._verify_state_before.pop(req_id, None)

    def _verify_completed_recv(self, req_id: ReqId) -> None:
        self._verify_landed(req_id)
        self._verify_kept_prefix(req_id)
        self._verify_state_landed(req_id)

    def _discard_unawaited_write_digests(self, req_id: ReqId) -> None:
        with self._write_reports_lock:
            self._write_state_digests.pop(req_id, None)

    def _record_write_done_digests(self, req_id: ReqId, report: dict[str, Any]) -> None:
        state_digest = report.get("state_digest")
        if state_digest is not None:
            self._write_state_digests[req_id] = state_digest

    @staticmethod
    def _rejects_transfer_subset(req_id: ReqId, meta: ReqMeta) -> bool:
        """Whether the request asks for a subset neither direction implements.

        A read moves every block and a push the blocks past
        ``num_computed_blocks``, paired one to one. A source stride is not
        implemented: that pairing would put blocks in the wrong place.
        """
        if getattr(meta, "src_block_skip_factor", 1) != 1:
            logger.error(
                "req %s: src_block_skip_factor=%s is not implemented by the "
                "MoRIIO connector; blocks would be paired one to one",
                req_id,
                meta.src_block_skip_factor,
            )
            return True
        return False

    def _request_write(self, req_id: ReqId, meta: ReqMeta) -> None:
        """Ask the producer to push this request's KV into our blocks.

        The consumer half of serial WRITE mode. The producer has already run
        the prefill and holds the source blocks until it reports back or they
        expire, so all that is left is to tell it where to write.
        """
        if self._rejects_transfer_subset(req_id, meta):
            self._fail_before_transfer(req_id, meta)
            return
        # Past the prefix this decode keeps, on both ends of the pairing.
        kept = meta.num_computed_blocks
        dst = [int(b) for b in meta.local_block_ids[kept:]]
        src = [int(b) for b in (meta.remote_block_ids or [])[kept:]]
        try:
            self._source_covers(f"req {req_id}", dst, src)
        except ValueError as error:
            logger.error("%s", error)
            self._fail_before_transfer(req_id, meta)
            return
        src_slot = int(getattr(meta, "remote_slot_index", -1))
        dst_slot = int(getattr(meta, "local_slot_index", -1))
        raw_remote_tp = int(meta.tp_size or 0)
        remote_tp_size = raw_remote_tp or self.tp_size
        if self._rejects_write_request(req_id, src_slot, dst_slot, raw_remote_tp):
            self._fail_before_transfer(req_id, meta)
            return

        if self._verify_kv:
            self._record_write_verify(req_id, dst, dst_slot)
            self._note_kept_prefix(req_id, meta.local_block_ids[:kept])
        port = int(meta.remote_handshake_port) + get_port_offset(
            int(meta.remote_dp_rank or 0), self.tp_rank, remote_tp_size
        )
        # The producer starts no push after this. Wall clock, so P and D clocks
        # must agree to well within ATOM_PD_FAILED_WRITE_HOLD_S.
        deadline = time.time() + self._write_timeout_s
        request = {
            "transfer_id": self.request_id_to_transfer_id.get(req_id, meta.transfer_id),
            "decode_req_id": req_id,
            "decode_server_id": self._server_id,
            "decode_host": self.local_ip,
            "decode_handshake_port": self.base_handshake_port,
            "decode_dp_rank": self.dp_rank,
            "decode_tp_size": self.tp_size,
            "dst_block_ids": dst,
            "src_block_ids": src[: len(dst)],
            "deadline": deadline,
            "src_slot_index": src_slot,
            "dst_slot_index": dst_slot,
        }
        try:
            self.moriio_wrapper.send_message(
                [MoRIIOConstants.WRITE_REQ, msgpack.dumps(request)],
                meta.remote_host,
                port,
            )
        except Exception:
            # Same reasoning as the read path: this runs on the busy_loop.
            logger.exception("req %s: could not ask the producer to push KV", req_id)
            self._discard_write_verify(req_id)
            self._fail_before_transfer(req_id, meta)
            return
        self._awaiting_write[req_id] = (deadline, meta)

    def merge_contiguous_blocks(
        self,
        offsets_local: list[int],
        offsets_remote: list[int],
        sizes: list[int],
        assume_sorted: bool = False,
    ) -> tuple[list[int], list[int], list[int]]:
        n = len(offsets_local)
        if n == 0:
            return [], [], []
        if not (n == len(offsets_remote) == len(sizes)):
            raise ValueError("Input list lengths mismatch")
        local_arr = np.fromiter(offsets_local, dtype=np.int64, count=n)
        remote_arr = np.fromiter(offsets_remote, dtype=np.int64, count=n)
        sizes_arr = np.fromiter(sizes, dtype=np.int64, count=n)

        if assume_sorted:
            local_sorted = local_arr
            remote_sorted = remote_arr
            sizes_sorted = sizes_arr
        else:
            if np.all(local_arr[:-1] <= local_arr[1:]):
                local_sorted = local_arr
                remote_sorted = remote_arr
                sizes_sorted = sizes_arr
            else:
                sort_idx = np.argsort(local_arr, kind="stable")
                local_sorted = local_arr[sort_idx]
                remote_sorted = remote_arr[sort_idx]
                sizes_sorted = sizes_arr[sort_idx]

        if n == 1:
            return (
                [int(local_sorted[0])],
                [int(remote_sorted[0])],
                [int(sizes_sorted[0])],
            )

        diff_local = local_sorted[1:] - local_sorted[:-1]
        diff_remote = remote_sorted[1:] - remote_sorted[:-1]
        prev_size = sizes_sorted[:-1]

        contiguous = (diff_local == prev_size) & (diff_remote == prev_size)

        if not contiguous.any():
            return local_sorted.tolist(), remote_sorted.tolist(), sizes_sorted.tolist()

        if contiguous.all():
            total_size = int(sizes_sorted.sum())
            return [int(local_sorted[0])], [int(remote_sorted[0])], [total_size]

        break_positions = np.flatnonzero(~contiguous) + 1
        segment_starts = np.concatenate(([0], break_positions))
        segment_ends = np.concatenate((break_positions, [n]))

        seg_count = len(segment_starts)
        merged_local = [0] * seg_count
        merged_remote = [0] * seg_count
        merged_sizes = [0] * seg_count

        for si in range(seg_count):
            s = segment_starts[si]
            e = segment_ends[si]
            merged_local[si] = int(local_sorted[s])
            merged_remote[si] = int(remote_sorted[s])

            merged_sizes[si] = int(
                local_sorted[e - 1] + sizes_sorted[e - 1] - local_sorted[s]
            )

        return merged_local, merged_remote, merged_sizes

    @staticmethod
    def _source_covers(label: str, dst: list[int], src: list[int]) -> None:
        """Raise unless every destination block has a source block.

        A longer source is normal: the producer's table also covers the token
        it generated, which the consumer never allocates for.
        """
        if len(src) < len(dst):
            raise ValueError(
                f"{label}: {len(dst)} destination blocks but only {len(src)} "
                "source blocks; the tail of the prompt's KV has no source"
            )

    def _get_or_build_sessions(
        self, remote_engine_id: str
    ) -> tuple[list[tuple[dict, dict]], MoRIIOAgentMetadata]:
        """Return cached RDMA sessions for the remote engine, building if needed.

        With chunked registration, local block ``b`` and remote block ``r``
        may reside in different chunks, so we build a local x remote session
        grid for K chunks and another for V chunks.

        Returns ``(per_layer_sessions, remote_meta)`` where each layer
        entry is ``(k_sessions_dict, v_sessions_dict)`` keyed by
        ``(local_chunk_idx, remote_chunk_idx)``.
        """
        if remote_engine_id not in self._built_sessions:
            nk = self.num_k_chunks
            remote_meta = self.remote_moriio_metadata[remote_engine_id]
            # Both ends cut a pool at the same blocks per chunk, which depends
            # only on the size of a block, but each registers as many chunks as
            # its own pool needs. P and D size their KV caches independently,
            # so one can cross a chunk boundary the other does not.
            remote_nk = -(-remote_meta.num_blocks // self.blocks_per_chunk)
            per_layer_sessions: list[tuple[dict, dict]] = []
            remote_layers = self.layer_name_to_remote_kv_cache_metadata[
                remote_engine_id
            ]
            for ln, local_metas in self.layer_name_to_local_kv_cache_metadata.items():
                if ln not in remote_layers:
                    raise ValueError(
                        f"layer {ln}: {remote_engine_id} did not advertise per-layer "
                        "RDMA descriptors; both ends must run the same backend and "
                        "model"
                    )
                remote_metas = remote_layers[ln]
                has_v = len(local_metas) > nk
                if len(remote_metas) != remote_nk * (2 if has_v else 1):
                    raise ValueError(
                        f"layer {ln}: {remote_engine_id} advertised "
                        f"{len(remote_metas)} descriptors for "
                        f"{remote_meta.num_blocks} blocks, not {remote_nk} per "
                        f"cache at {self.blocks_per_chunk} blocks per chunk"
                    )
                # Packed descriptors carry the owning engine's key, so equal
                # bytes mean the handshake handed back our own. Every transfer
                # would then copy this rank onto itself and still report
                # success.
                if local_metas == remote_metas:
                    raise ValueError(
                        f"layer {ln}: {remote_engine_id} advertised descriptors "
                        "byte-identical to ours; every transfer would copy this "
                        "rank's own blocks and the KV would never arrive"
                    )

                def _unpack(packed):
                    return self.moriio_wrapper.get_unpack_memory_metadata(packed)

                # K sessions: grid over the first nk / remote_nk entries
                k_sessions: dict[tuple[int, int], Any] = {}
                for lci in range(nk):
                    for rci in range(remote_nk):
                        local_md = _unpack(local_metas[lci])
                        remote_md = _unpack(remote_metas[rci])
                        k_sessions[(lci, rci)] = self.moriio_wrapper.build_session(
                            local_md, remote_md
                        )

                # V sessions: the same grid over the entries after the K chunks
                v_sessions: dict[tuple[int, int], Any] = {}
                if has_v:
                    for lci in range(nk):
                        for rci in range(remote_nk):
                            local_md = _unpack(local_metas[nk + lci])
                            remote_md = _unpack(remote_metas[remote_nk + rci])
                            v_sessions[(lci, rci)] = self.moriio_wrapper.build_session(
                                local_md, remote_md
                            )

                per_layer_sessions.append((k_sessions, v_sessions))

            logger.info(
                "Built %d K sessions + %d V sessions per layer for %s",
                len(k_sessions),
                len(v_sessions),
                remote_engine_id,
            )
            self._built_sessions[remote_engine_id] = per_layer_sessions

        return (
            self._built_sessions[remote_engine_id],
            self.remote_moriio_metadata[remote_engine_id],
        )

    def _get_or_build_state_sessions(self, engine_id: str) -> list[tuple[Any, int]]:
        """``(session, bytes_per_slot)`` per state tensor, in registration order.

        Built once per consumer, after checking it registered the same state
        tensors with the same slot size: any difference would land every
        request's state at the wrong offset without failing a write.
        """
        if engine_id not in self._built_state_sessions:
            remote = self.remote_moriio_metadata[engine_id]
            ours = {
                name: slot_bytes
                for name, (_, slot_bytes, _) in self._state_tensors.items()
            }
            theirs = remote.state_slot_bytes or {}
            if theirs != ours:
                raise ValueError(
                    f"{engine_id} registered {len(theirs)} per-request state "
                    f"tensors to our {len(ours)}, or with other slot sizes"
                )
            unpack = self.moriio_wrapper.get_unpack_memory_metadata
            sessions = []
            for name, (desc, slot_bytes, _) in self._state_tensors.items():
                remote_desc = remote.state_descs[name]
                if remote_desc == desc:
                    # Our own descriptor back: every write would copy this
                    # rank's slot onto itself and still succeed.
                    raise ValueError(f"{engine_id} advertised our own {name}")
                session = self.moriio_wrapper.build_session(
                    unpack(desc), unpack(remote_desc)
                )
                sessions.append((session, slot_bytes))
            self._built_state_sessions[engine_id] = sessions
        return self._built_state_sessions[engine_id]

    def _verify_rows_for(self, local_block_ids: list[int], is_mla: bool) -> Any:
        """Row indices into dim 0 covered by the given blocks.

        MLA lays dim 0 out as tokens, so a block spans ``block_size`` rows;
        every other layout indexes blocks directly.
        """
        import torch

        first_layer = next(iter(self.layer_name_to_local_kv_cache_metadata))
        device = self.kv_caches[first_layer].k_cache.device
        idx = torch.as_tensor(local_block_ids, dtype=torch.int64, device=device)
        if not is_mla:
            return idx
        offsets = torch.arange(
            self.kv_cache_block_size, dtype=torch.int64, device=device
        )
        return (idx[:, None] * self.kv_cache_block_size + offsets[None, :]).reshape(-1)

    def _verify_digest(self, rows: Any) -> dict[str, int]:
        """Position-weighted byte digest of ``rows`` in each layer's K plane,
        and in its V plane (``<layer>.v``) where it has one.

        Read as uint8 so the digest is dtype-agnostic, and stacked so all
        planes cost one device sync rather than one each. Weighted because a
        reused block still holds an earlier request's KV, and under a plain
        byte sum new KV with the same total looks like KV that never landed.
        """
        import torch

        planes = {}
        for name in self.layer_name_to_local_kv_cache_metadata:
            cache = self.kv_caches[name]
            planes[name] = cache.k_cache
            if cache.v_cache is not None:
                planes[f"{name}.v"] = cache.v_cache
        # A few rows at a time (`_select_sum`): the scratch stays bounded
        # however long the prompt. Weights stay below 2**16, so even a full
        # 1M-token prompt sums far inside int64.
        sums = [_select_sum(plane, rows) for plane in planes.values()]
        return dict(zip(planes, torch.stack(sums).tolist()))

    def _verify_landed(self, req_id: ReqId) -> None:
        """Report K/V planes whose destination never changed across the transfer."""
        rows = self._verify_rows.pop(req_id, None)
        before = self._verify_before.pop(req_id, None)
        if rows is None or before is None:
            return
        after = self._verify_digest(rows)
        unchanged = [name for name, value in before.items() if after[name] == value]
        if unchanged:
            # A digest of 0 on both sides means the destination is still the
            # zeroed buffer; a non-zero one that did not move means an earlier
            # request's bytes were there and the transfer left them alone.
            logger.error(
                "[moriio-verify] req %s: %d of %d K/V planes unchanged after the "
                "transfer reported done (first %s, digest %d -> %d, rows=%d) -- "
                "decode will attend over KV that never arrived",
                req_id,
                len(unchanged),
                len(before),
                unchanged[0],
                before[unchanged[0]],
                after[unchanged[0]],
                rows.numel(),
            )
        else:
            logger.info(
                "[moriio-verify] req %s: all %d K/V planes changed (%d rows)",
                req_id,
                len(before),
                rows.numel(),
            )

    def _verify_kept_prefix(self, req_id: ReqId) -> None:
        """Report a prefix block the receive kept, yet wrote into."""
        kept = self._verify_kept.pop(req_id, None)
        if kept is None:
            return
        rows, before = kept
        after = self._verify_digest(rows)
        changed = [name for name, value in before.items() if after[name] != value]
        if changed:
            logger.error(
                "[moriio-verify] req %s: %d of %d K/V planes changed in the %d "
                "prefix rows the receive kept (first %s) -- it wrote into blocks "
                "other requests may share",
                req_id,
                len(changed),
                len(before),
                rows.numel(),
                changed[0],
            )
        else:
            logger.info(
                "[moriio-verify] req %s: %d kept prefix rows unchanged",
                req_id,
                rows.numel(),
            )

    def _state_digest(self, slot: int) -> dict[str, int]:
        """Position-weighted byte digest of one slot in every state tensor.

        Weighted like `_verify_digest`, so a slot still holding an earlier
        request's state with the same byte sum reads as different.
        """
        import torch

        sums = [
            _weighted_sum(tensor[slot].reshape(-1).view(torch.uint8))
            for _, _, tensor in self._state_tensors.values()
        ]
        return dict(zip(self._state_tensors, torch.stack(sums).tolist()))

    def _verify_state_landed(self, req_id: ReqId) -> None:
        """Compare the destination slot with the producer's source digest."""
        entry = self._verify_state_before.pop(req_id, None)
        with self._write_reports_lock:
            source = self._write_state_digests.pop(req_id, None)
        if entry is None:
            return
        slot, before = entry
        after = self._state_digest(slot)
        if source is None:
            logger.error(
                "[moriio-verify] req %s: the producer sent no state digest", req_id
            )
            return
        differ = [name for name, value in after.items() if source.get(name) != value]
        if differ:
            logger.error(
                "[moriio-verify] req %s: %d of %d state tensors differ from the "
                "producer's slot (first %s: %d before, %d after, producer %d) -- "
                "decode will resume from state the prompt never produced",
                req_id,
                len(differ),
                len(after),
                differ[0],
                before[differ[0]],
                after[differ[0]],
                source.get(differ[0], -1),
            )
        else:
            logger.info(
                "[moriio-verify] req %s: all %d state tensors match the producer",
                req_id,
                len(after),
            )

    def _read_blocks(
        self,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        dst_engine_id: str,
        request_id: str,
        remote_host: str,
        remote_handshake_port: int,
        remote_dp_rank: int = 0,
        remote_tp_size: int = 0,
    ) -> None:
        """Issue RDMA reads for all layers of a single request.

        Block pairs are grouped by ``(local_chunk_idx, remote_chunk_idx)``
        and chunk-relative offsets are computed.  Each group issues a
        separate RDMA batch read using the matching session from the local x
        remote chunk grid.

        Transfer statuses are stored for later polling in
        :meth:`_pop_done_transfers`.
        """

        # Checked before anything else, because _group_offsets pairs what it
        # can and drops the rest silently. The two lists are legitimately
        # different lengths: the producer's block table also covers the token
        # it generated, which the consumer gets as first_token_id and does not
        # allocate for. Extra producer blocks are therefore the normal case and
        # the prefix pairing is what we want. Fewer is not: the consumer would
        # be left attending over blocks nobody filled.
        self._source_covers(f"req {request_id}", local_block_ids, remote_block_ids)
        if len(remote_block_ids) > len(local_block_ids):
            logger.debug(
                "req %s: producer offered %d blocks for %d local; pairing the "
                "first %d",
                request_id,
                len(remote_block_ids),
                len(local_block_ids),
                len(local_block_ids),
            )

        logger.debug(
            "Reading %d blocks for req %s from %s (tp_rank=%d, remote_dp_rank=%d)",
            len(local_block_ids),
            request_id,
            dst_engine_id,
            self.tp_rank,
            remote_dp_rank,
        )

        dp_engine_id = self._engine_name_with_dp(dst_engine_id, remote_dp_rank)
        sessions, _remote_meta = self._get_or_build_sessions(dp_engine_id)

        is_mla, per_block_bytes = self._kv_layout()
        groups = self._group_offsets(local_block_ids, remote_block_ids, per_block_bytes)

        # Notify port = base handshake port + offset(remote_dp_rank, local_tp_rank).
        # Strided by the *remote* TP size, since the port belongs to the peer.
        notify_port = remote_handshake_port + get_port_offset(
            remote_dp_rank, self.tp_rank, remote_tp_size or self.tp_size
        )

        layer_names = list(self.layer_name_to_local_kv_cache_metadata.keys())

        if self._verify_kv:
            rows = self._verify_rows_for(local_block_ids, is_mla)
            self._verify_rows[request_id] = rows
            self._verify_before[request_id] = self._verify_digest(rows)

        for layer_idx, layer_name in enumerate(layer_names):
            k_sessions, v_sessions = sessions[layer_idx]

            for (lci, rci), (l_offs, r_offs, szs) in groups.items():
                # K read
                status = self.moriio_wrapper.read_remote_data(
                    szs, l_offs, r_offs, k_sessions[(lci, rci)]
                )
                with self.moriio_wrapper.lock:
                    self._recving_transfers[request_id].append(status)
                    self._recving_transfers_callback_addr[request_id] = (
                        remote_host,
                        str(notify_port),
                        dp_engine_id,
                    )

                # V read (same chunk-relative offsets)
                if v_sessions:
                    status = self.moriio_wrapper.read_remote_data(
                        szs, l_offs, r_offs, v_sessions[(lci, rci)]
                    )
                    with self.moriio_wrapper.lock:
                        self._recving_transfers[request_id].append(status)

        logger.debug(
            "RDMA read issued for req %s (%d layers, %d chunk groups) "
            "from %s (dp_rank=%d, notify_port=%d)",
            request_id,
            len(layer_names),
            len(groups),
            dst_engine_id,
            remote_dp_rank,
            notify_port,
        )

    def _kv_layout(self) -> tuple[bool, int]:
        """``(is_mla, per_block_bytes)`` for the registered KV cache.

        MLA lays dim 0 out as tokens, so a block spans ``block_size`` rows of
        it; every other layout indexes blocks directly.
        """
        first_layer = next(iter(self.layer_name_to_local_kv_cache_metadata))
        cache_tensor = self.kv_caches[first_layer].k_cache
        is_mla = self.kv_caches[first_layer].v_cache is None
        rows_per_block = self.kv_cache_block_size if is_mla else 1
        per_block_bytes = (
            rows_per_block * cache_tensor.stride(0) * cache_tensor.element_size()
        )

        # Every layer moves with offsets derived from the first layer's stride,
        # so a layer shaped differently would be transferred at the wrong
        # addresses without ever failing a transfer.
        for name in self.layer_name_to_local_kv_cache_metadata:
            other = self.kv_caches[name].k_cache
            if other.shape != cache_tensor.shape or other.stride() != (
                cache_tensor.stride()
            ):
                raise ValueError(
                    f"layer {name} is shaped {tuple(other.shape)}/"
                    f"{other.stride()} but offsets come from {first_layer} "
                    f"shaped {tuple(cache_tensor.shape)}/{cache_tensor.stride()}"
                )

        if not self._logged_layout:
            self._logged_layout = True
            logger.info(
                "[moriio-layout] is_mla=%s layers=%d block_size=%d "
                "per_block_bytes=%d blocks_per_chunk=%s k_chunks=%d shape=%s",
                is_mla,
                len(self.layer_name_to_local_kv_cache_metadata),
                self.kv_cache_block_size,
                per_block_bytes,
                self.blocks_per_chunk,
                self.num_k_chunks,
                tuple(cache_tensor.shape),
            )
        return is_mla, per_block_bytes

    def _group_offsets(
        self,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        per_block_bytes: int,
    ) -> dict[tuple[int, int], tuple[list[int], list[int], list[int]]]:
        """Chunk-relative byte offsets of each block pair, grouped by chunk pair.

        Pairs positionally and stops at the shorter list; callers check the
        lengths first. Each ``(local_chunk, remote_chunk)`` group is one batch
        on the matching session of the local x remote grid. Shared by both
        directions, so a read and a write of the same pair always touch the
        same bytes.
        """
        bpc = self.blocks_per_chunk
        groups: dict[tuple[int, int], tuple[list[int], list[int], list[int]]] = {}
        for lb, rb in zip(local_block_ids, remote_block_ids):
            key = (lb // bpc, rb // bpc)
            if key not in groups:
                groups[key] = ([], [], [])
            groups[key][0].append((lb % bpc) * per_block_bytes)
            groups[key][1].append((rb % bpc) * per_block_bytes)
            groups[key][2].append(per_block_bytes)
        return groups

    def _write_blocks(self, request: dict[str, Any], engine_id: str) -> list[Any]:
        """Push our source blocks into the consumer's; return the statuses.

        The producer half of serial WRITE mode. Local here is our source and
        remote the consumer's destination, the same positional pairing the
        read path uses, issued from the other end.
        """
        dst = [int(b) for b in request["dst_block_ids"]]
        src = [int(b) for b in request["src_block_ids"]]
        self._source_covers(f"transfer {request['transfer_id']}", dst, src)
        if self._regions is not None:
            return self._write_regions(request, engine_id)
        sessions, _remote_meta = self._get_or_build_sessions(engine_id)
        # Before any block write: a request that cannot carry its state must not
        # leave a half-filled destination behind.
        state_writes = self._state_writes(request, engine_id)
        _is_mla, per_block_bytes = self._kv_layout()
        groups = self._group_offsets(src[: len(dst)], dst, per_block_bytes)

        statuses: list[Any] = []
        try:
            for k_sessions, v_sessions in sessions:
                for (lci, rci), (l_offs, r_offs, szs) in groups.items():
                    statuses.append(
                        self.moriio_wrapper.write_remote_data_status(
                            szs, l_offs, r_offs, k_sessions[(lci, rci)]
                        )
                    )
                    if v_sessions:
                        statuses.append(
                            self.moriio_wrapper.write_remote_data_status(
                                szs, l_offs, r_offs, v_sessions[(lci, rci)]
                            )
                        )
            for session, size, local_offset, remote_offset in state_writes:
                statuses.append(
                    self.moriio_wrapper.write_remote_data_status(
                        [size], [local_offset], [remote_offset], session
                    )
                )
        except Exception:
            if not statuses:
                raise
            # Settled like any failed push, so the source blocks stay held
            # until the writes already posted can no longer read them.
            logger.exception(
                "transfer %s: could not post every write", request["transfer_id"]
            )
            statuses.append(_POST_FAILED)
        logger.debug(
            "RDMA write issued for transfer %s: %d blocks, %d layers, %d chunk "
            "groups, %d state tensors to %s",
            request["transfer_id"],
            len(dst),
            len(sessions),
            len(groups),
            len(state_writes),
            engine_id,
        )
        return statuses

    def _state_writes(
        self, request: dict[str, Any], engine_id: str
    ) -> list[tuple[Any, int, int, int]]:
        """``(session, size, local_offset, remote_offset)`` per state tensor.

        Empty for a model without per-request state. Raises when the request
        cannot carry the state, before anything has been written.
        """
        if not self._state_tensors:
            return []
        transfer_id = request["transfer_id"]
        src = int(request.get("src_slot_index", -1))
        dst = int(request.get("dst_slot_index", -1))
        remote_slots = self.remote_moriio_metadata[engine_id].num_state_slots
        if not (0 <= src < self._num_state_slots and 0 <= dst < remote_slots):
            raise ValueError(
                f"transfer {transfer_id}: state slot {src} -> {dst} is out of "
                f"range ({self._num_state_slots} -> {remote_slots} slots)"
            )
        decode_tp_size = int(request.get("decode_tp_size") or self.tp_size)
        if decode_tp_size != self.tp_size:
            # Each rank holds only its own heads' state, so rank i has to land
            # on rank i of a consumer sharded the same way.
            raise ValueError(
                f"transfer {transfer_id}: per-request state is sharded over TP "
                f"{self.tp_size}, the consumer runs TP {decode_tp_size}"
            )
        sessions = self._get_or_build_state_sessions(engine_id)
        if self._verify_kv:
            request["state_digest"] = self._state_digest(src)
        return [
            (session, slot_bytes, src * slot_bytes, dst * slot_bytes)
            for session, slot_bytes in sessions
        ]

    def _service_write_requests(self) -> None:
        """Start queued pushes and report the ones that have finished.

        Runs on the worker thread from ``get_finished``, which the engine keeps
        calling while finished prefills hold deferred blocks, so a request is
        served even when no batch is running. One whose source is not held any more
        never gets here (``_queue_write_request``).
        """
        while True:
            try:
                request = self._write_requests.get_nowait()
            except queue.Empty:
                break
            self._accept_write_request(request)
        self._forget_finished_writes()

        waiting: list[tuple[dict[str, Any], float]] = []
        now = time.time()
        for request, queued_at in self._pending_writes:
            deadline = request.get("deadline")
            if deadline is not None and now > float(deadline):
                logger.error(
                    "transfer %s: its push deadline, or the time its source is "
                    "kept for, passed before the push could start",
                    request["transfer_id"],
                )
                self._finish_write(request, ok=False)
                continue
            ready = self._write_target_ready(request)
            if ready is None:
                if time.monotonic() - queued_at > self._handshake_timeout_s:
                    logger.error(
                        "transfer %s: no handshake with the consumer after %.0fs",
                        request["transfer_id"],
                        self._handshake_timeout_s,
                    )
                    self._finish_write(request, ok=False)
                else:
                    waiting.append((request, queued_at))
                continue
            if not ready:
                self._finish_write(request, ok=False)
                continue
            if self._has_transfer_slots and not self._state_source_ready(request):
                if time.monotonic() - queued_at > self._handshake_timeout_s:
                    logger.error(
                        "transfer %s: its state never reached transfer slot %s",
                        request["transfer_id"],
                        request.get("src_slot_index"),
                    )
                    self._finish_write(request, ok=False)
                else:
                    waiting.append((request, queued_at))
                continue
            try:
                statuses = self._write_blocks(request, self._write_engine_id(request))
            except Exception:
                logger.exception(
                    "transfer %s: could not push KV to the consumer",
                    request["transfer_id"],
                )
                self._forget_peer(self._write_engine_id(request))
                self._finish_write(request, ok=False)
                continue
            self._sending_writes[int(request["transfer_id"])] = (statuses, request)
        self._pending_writes = waiting

        for transfer_id, (statuses, request) in list(self._sending_writes.items()):
            # The consumer frees its blocks once told, so every write must
            # have settled first.
            if not all(status.Succeeded() or status.Failed() for status in statuses):
                continue
            failed = [status for status in statuses if status.Failed()]
            if failed:
                logger.error(
                    "%s write failed for transfer %s: %d of %d transfers "
                    "failed, first: %s (code %s)",
                    self._write_protocol_name,
                    transfer_id,
                    len(failed),
                    len(statuses),
                    failed[0].Message(),
                    failed[0].Code(),
                )
                self._forget_peer(self._write_engine_id(request))
                self._finish_write(request, ok=False)
            else:
                self._finish_write(request, ok=True)

    def _queue_write_request(self, request: Any) -> None:
        """Queue a push for the worker thread, which owns the RDMA engine, or
        refuse it if this prefill did not answer it or gives its source back. Runs on
        the listener thread: a prefill that holds no source and has no request to run
        does not poll its workers."""
        if not self._is_valid_write_request(request):
            return
        transfer_id, server_id = read_transfer_id(request["transfer_id"])
        req_id, take_by = _read_source(transfer_id)
        # Whatever the consumer's version or clock says; the scheduler gives the
        # source back a hold later (`_source_expiry`).
        start_by = take_by + self._write_timeout_s
        if server_id != self._server_id or time.time() > start_by:
            logger.error(
                "transfer %s %s (%s); failing the push",
                request["transfer_id"],
                (
                    "was answered by another prefill than this one"
                    if server_id != self._server_id
                    else "was asked for past ATOM_PD_SEND_TIMEOUT_S at this prefill"
                ),
                self._server_id,
            )
            # Only reported: the request id may be another request's by now.
            self._report_write(request, ok=False)
            return
        request["deadline"] = min(start_by, float(request.get("deadline") or start_by))
        request["transfer_id"] = req_id
        self._write_requests.put(request)

    def _accept_write_request(self, request: dict[str, Any]) -> None:
        """Queue a push, unless it is a second ask for the same transfer."""
        transfer_id = int(request["transfer_id"])
        if transfer_id not in self._write_ids:
            self._write_ids[transfer_id] = None
            self._pending_writes.append((request, time.monotonic()))
        elif self._write_ids[transfer_id] is None:
            logger.warning(
                "transfer %s: ignoring a second WRITE_REQ while the first is "
                "still being served",
                transfer_id,
            )
        else:
            logger.error(
                "transfer %s: WRITE_REQ for a push that already finished; its "
                "source blocks may belong to another request now",
                transfer_id,
            )
            self._finish_write(request, ok=False)

    def _forget_finished_writes(self) -> None:
        """Drop finished ids after the write timeout plus the hold; a second
        ask later than that is not caught."""
        cutoff = (
            time.monotonic() - self._write_timeout_s - envs.ATOM_PD_FAILED_WRITE_HOLD_S
        )
        while self._finished_writes and self._finished_writes[0][0] < cutoff:
            _, transfer_id = self._finished_writes.popleft()
            finished = self._write_ids.get(transfer_id)
            if finished is not None and finished < cutoff:
                del self._write_ids[transfer_id]

    @staticmethod
    def _is_valid_write_request(request: Any) -> bool:
        """Whether a WRITE_REQ has every field the push and its report need.

        Checked before it is queued because the fields are indexed and cast on
        the worker thread, where one bad request would take down the rank. A
        malformed one names nothing that could be released or answered, so it
        is dropped.
        """
        try:
            _read_source(read_transfer_id(request["transfer_id"])[0])
            int(request["decode_handshake_port"])
            int(request.get("decode_dp_rank", 0))
            int(request.get("decode_tp_size") or 0)
            float(request.get("deadline") or 0.0)
            int(request.get("src_slot_index", -1))
            int(request.get("dst_slot_index", -1))
            valid = (
                "decode_req_id" in request
                and isinstance(request["decode_host"], str)
                and isinstance(request["dst_block_ids"], list)
                and isinstance(request["src_block_ids"], list)
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            logger.error(
                "Dropping malformed WRITE_REQ with fields %s",
                sorted(request) if isinstance(request, dict) else type(request),
            )
        return valid

    @classmethod
    def _write_engine_id(cls, request: dict[str, Any]) -> str:
        """The dp-suffixed id the consumer's sessions are cached under."""
        return cls._engine_name_with_dp(
            f"{request['decode_host']}:{request['decode_handshake_port']}",
            int(request.get("decode_dp_rank", 0)),
        )

    def _write_target_ready(self, request: dict[str, Any]) -> bool | None:
        """Whether we can write to this consumer yet: True, False, or None.

        None means the handshake is still running. It runs on the handshake
        executor rather than here, so an unreachable consumer cannot freeze
        this rank's worker loop.
        """
        engine_id = self._write_engine_id(request)
        with self._handshake_lock:
            if engine_id in self._remote_agents:
                return True
            future = self._write_handshakes.get(engine_id)
            if future is None:
                future = self._handshake_executor.submit(
                    self._execute_handshake,
                    request["decode_host"],
                    int(request["decode_handshake_port"]),
                    int(request.get("decode_tp_size") or self.tp_size),
                    engine_id,
                    int(request.get("decode_dp_rank", 0)),
                )
                self._write_handshakes[engine_id] = future
            if not future.done():
                return None
            # Dropped either way: success is recorded in _remote_agents, and a
            # failure is retried by the next request on base RDMA (subclasses
            # such as MoRIIOFabricConnector may cache incompatible peers for
            # self._handshake_timeout_s).
            del self._write_handshakes[engine_id]
            try:
                self._remote_agents[engine_id] = future.result()
            except Exception:
                logger.exception("Handshake with consumer %s failed", engine_id)
                return False
            return True

    def _build_write_done_report(
        self, request: dict[str, Any], ok: bool
    ) -> dict[str, Any]:
        report: dict[str, Any] = {
            "decode_req_id": request["decode_req_id"],
            "decode_server_id": request.get("decode_server_id"),
            "ok": ok,
        }
        if ok and "state_digest" in request:
            report["state_digest"] = request["state_digest"]
        return report

    def _finish_write(self, request: dict[str, Any], ok: bool) -> None:
        """Release the source blocks and tell the consumer how the push went."""
        transfer_id = int(request["transfer_id"])
        self._sending_writes.pop(transfer_id, None)
        finished = time.monotonic()
        self._write_ids[transfer_id] = finished
        self._finished_writes.append((finished, transfer_id))
        # Released whatever happened: a consumer told the push failed has no
        # reason to come back for these blocks.
        with self._done_sending_lock:
            self.done_sending.add(transfer_id)
        self._report_write(request, ok)

    def _report_write(self, request: dict[str, Any], ok: bool) -> None:
        """Tell the consumer how the push went."""
        port = int(request["decode_handshake_port"]) + get_port_offset(
            int(request.get("decode_dp_rank", 0)),
            self.tp_rank,
            int(request.get("decode_tp_size") or self.tp_size),
        )
        report = self._build_write_done_report(request, ok)
        try:
            self.moriio_wrapper.send_message(
                [MoRIIOConstants.WRITE_DONE, msgpack.dumps(report)],
                request["decode_host"],
                port,
            )
        except Exception:
            logger.exception(
                "transfer %s: could not report the push to the consumer",
                request["transfer_id"],
            )

    def _collect_write_reports(
        self, done_recving: set[ReqId], failed_recving: set[ReqId]
    ) -> None:
        """Move producer reports, and pushes that never got one, into the sets.

        A push never reported fails a hold past its deadline: no push starts
        after the deadline, and one started before it has the hold to finish.
        """
        with self._write_reports_lock:
            reports, self._write_reports = self._write_reports, {}
        for req_id, ok in reports.items():
            if self._awaiting_write.pop(req_id, None) is None:
                if self._verify_kv:
                    self._discard_unawaited_write_digests(req_id)
                logger.warning("Write report for req %s, which is not waiting", req_id)
                continue
            if ok:
                done_recving.add(req_id)
            else:
                self._hold_failure(req_id)

        hold_s = envs.ATOM_PD_FAILED_WRITE_HOLD_S
        now = time.time()
        for req_id, (deadline, meta) in list(self._awaiting_write.items()):
            if now > deadline + hold_s:
                logger.error(
                    "req %s: no report from the producer %.0fs past its push "
                    "deadline; failing it",
                    req_id,
                    hold_s,
                )
                del self._awaiting_write[req_id]
                failed_recving.add(req_id)
                # In case the WRITE_REQ never arrived and the producer still
                # holds the source blocks.
                self._notify_producer(req_id, meta)

    def _hold_failure(self, req_id: ReqId) -> None:
        """Hold a failed receive's blocks for ATOM_PD_FAILED_WRITE_HOLD_S.

        The scheduler frees the blocks as soon as the failure is reported, and
        MoRI fails a batch on its first failed work request while the rest of
        it may still be landing.
        """
        hold_s = envs.ATOM_PD_FAILED_WRITE_HOLD_S
        self._held_failures[req_id] = time.monotonic() + hold_s
        if hold_s > 0:
            logger.warning(
                "req %s failed; its blocks stay held %.0fs before the failure "
                "is reported",
                req_id,
                hold_s,
            )

    def _report_held_failures(self, failed_recving: set[ReqId]) -> None:
        """Move the failures whose hold has ended into ``failed_recving``."""
        now = time.monotonic()
        for req_id, until in list(self._held_failures.items()):
            if until <= now:
                del self._held_failures[req_id]
                failed_recving.add(req_id)

    def _handshake_listener(
        self,
        metadata: MoRIIOAgentMetadata,
        ready_event: threading.Event,
        base_port: int,
        tp_rank: int,
        dp_rank: int,
        layer_name_to_local_kv_cache_metadata: dict[str, list[bytes]],
    ) -> None:
        """Background thread that serves metadata to incoming handshake requests.

        Handles four message types:
        - ``GET_META_MSG``: Responds with engine + per-layer KV cache metadata.
        - ``POP_DONE_RECV``: Records that the consumer finished reading the request.
        - ``WRITE_REQ`` (producer): queues a consumer's request for a push, or
          refuses it.
        - ``WRITE_DONE`` (consumer): records the producer's report on a push.
        """
        encoder = msgspec.msgpack.Encoder()
        encoded_data = encoder.encode(metadata)
        logger.info("Handshake listener ready (%d bytes metadata)", len(encoded_data))

        path = make_zmq_path("tcp", "*", base_port)
        logger.info("Handshake listener bound to %s", path)

        with _zmq_ctx(zmq.ROUTER, path) as sock:
            ready_event.set()
            while True:
                parts = sock.recv_multipart()
                identity, msg = parts[0], parts[1]

                if msg == MoRIIOConstants.GET_META_MSG:
                    # Phase 1: send engine metadata
                    sock.send_multipart((identity, b"", encoded_data))
                    logger.debug("Handshake: sent engine metadata to peer")
                    # Phase 2: send per-layer KV cache metadata
                    buf = msgpack.dumps(layer_name_to_local_kv_cache_metadata)
                    sock.send_multipart((identity, b"", buf))

                elif msg == MoRIIOConstants.POP_DONE_RECV:
                    if len(parts) < 3:
                        raise ValueError("POP_DONE_RECV missing request ID")
                    transfer_id, server_id = read_transfer_id(parts[2].decode())
                    if server_id != self._server_id:
                        logger.warning(
                            "Ignoring the release of transfer %s: another prefill "
                            "than this one (%s) answered it",
                            parts[2].decode(),
                            self._server_id,
                        )
                        continue
                    req_id, _ = _read_source(transfer_id)
                    with self._done_sending_lock:
                        self.done_sending.add(req_id)
                    logger.debug(
                        "Handshake listener: consumer finished reading req %d", req_id
                    )

                # A bad write frame is logged and dropped rather than raised:
                # this thread also serves every other peer's handshake.
                elif msg == MoRIIOConstants.WRITE_REQ:
                    try:
                        self._queue_write_request(msgpack.loads(parts[2]))
                    except Exception:
                        logger.exception("Dropping undecodable WRITE_REQ")

                elif msg == MoRIIOConstants.WRITE_DONE:
                    try:
                        report = msgpack.loads(parts[2])
                        req_id, ok = report["decode_req_id"], bool(report["ok"])
                        # None from a producer of an older version.
                        asked_by = report.get("decode_server_id")
                    except Exception:
                        logger.exception("Dropping undecodable WRITE_DONE")
                        continue
                    if asked_by not in (None, self._server_id):
                        logger.warning(
                            "Ignoring the report on req %s: another decode than this "
                            "one (%s) asked for the push",
                            req_id,
                            self._server_id,
                        )
                        continue
                    with self._write_reports_lock:
                        self._write_reports[req_id] = ok
                        if self._verify_kv:
                            self._record_write_done_digests(req_id, report)

                else:
                    logger.error("Unexpected handshake message type: %s", msg)
                    raise ValueError(f"Unexpected handshake message: {msg!r}")

    def _execute_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_dp_rank: int = 0,
    ) -> set[str]:
        """Perform a MoRIIO handshake with a remote engine instance.

        Connects to the remote handshake listener, exchanges engine and
        memory metadata, and registers the remote engine for RDMA ops.

        Returns:
            Set containing the remote agent name.
        """
        start_time = time.perf_counter()

        # Each (dp, tp) rank uses a unique port offset
        port_offset = get_port_offset(
            remote_dp_rank, self.tp_rank, remote_tp_size or self.tp_size
        )
        path = make_zmq_path("tcp", host, port + port_offset)
        logger.info("Initiating handshake on %s", path)
        timeout_s = min(
            MoRIIOConstants.HANDSHAKE_RECV_TIMEOUT_S, self._handshake_timeout_s
        )

        with _zmq_ctx(zmq.DEALER, path) as sock:
            # Every handshake shares one thread, so a dead peer must not hold it.
            sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))

            def recv() -> list[bytes]:
                try:
                    return sock.recv_multipart()
                except zmq.Again:
                    raise TimeoutError(
                        f"no reply from {path} within {timeout_s:.0f}s"
                    ) from None

            sock.send(MoRIIOConstants.GET_META_MSG)
            received_frame = recv()
            if len(received_frame) != 2 or received_frame[0] != b"":
                raise ValueError(f"Unexpected frame! {received_frame = }")

            metadata_bytes = received_frame[1]
            decoder = msgspec.msgpack.Decoder(MoRIIOAgentMetadata)
            metadata = decoder.decode(metadata_bytes)
            got_metadata_time = time.perf_counter()
            logger.info(
                "MoRIIO handshake: get metadata took: %s",
                got_metadata_time - start_time,
            )

            self.moriio_wrapper.remote_engine_ip = host
            remote_agent_name = self.moriio_wrapper.register_remote_engine(
                metadata.agent_metadata
            )

            logger.info(
                "MoRIIO handshake: registered"
                "remote agent %s for engine ID %s, path = %s",
                remote_agent_name,
                expected_engine_id,
                path,
            )

            if len(self.local_kv_cache_metadata) > 0:
                logger.warning(
                    "len(self.local_kv_cache_metadata) = %s,"
                    "maybe you didnt clear this buffer correctly",
                    len(self.local_kv_cache_metadata),
                )
                self.local_kv_cache_metadata = []
            if len(self.remote_kv_cache_metadata) > 0:
                logger.warning(
                    "len(self.remote_kv_cache_metadata) = %s,"
                    "maybe you didnt clear this buffer correctly",
                    len(self.remote_kv_cache_metadata),
                )
                self.remote_kv_cache_metadata = []

            received_frame = recv()
            if len(received_frame) != 2 or received_frame[0] != b"":
                raise ValueError(f"unexpected frame! {received_frame = }")
            buf = received_frame[1]
            with self._handshake_lock:
                # Built on what the peer had registered before.
                self._forget_peer_sessions(expected_engine_id)
                self.layer_name_to_remote_kv_cache_metadata[expected_engine_id] = (
                    msgpack.loads(buf)
                )
                self.remote_moriio_metadata[expected_engine_id] = metadata
                before = self._peer_servers.get(expected_engine_id)
                if before and before != metadata.server_id:
                    self._replaced_servers.add(before)
                self._peer_servers[expected_engine_id] = metadata.server_id
            setup_agent_time = time.perf_counter()
            logger.debug(
                "MoRIIO handshake: add agent took: %s",
                setup_agent_time - got_metadata_time,
            )

        return {remote_agent_name}

    def _initiate_background_handshake(
        self, req_id: str, remote_engine_id: EngineId, meta: ReqMeta
    ) -> None:
        """Queue the request for its reads once its producer rank is handshaken.

        Requests for a rank whose handshake is already running share it. The
        outcome goes on ``_ready_requests`` for ``get_finished``, which begins
        another for a request whose producer restarted since this one was begun.
        """
        logger.debug(
            "Initiating background handshake for req %s -> %s",
            req_id,
            remote_engine_id,
        )
        peer = self._engine_name_with_dp(
            remote_engine_id, int(meta.remote_dp_rank or 0)
        )
        _, server_id = read_transfer_id(meta.transfer_id)
        begun_for, future = self._read_handshakes.get(peer, ("", None))
        if future is None or future.done():
            self._start_read_handshakes(remote_engine_id, meta)
            begun_for, future = self._read_handshakes[peer]

        def _on_done(f: Future[set[str]], own=begun_for == server_id):
            self._ready_requests.put((req_id, meta, own, f.exception()))

        future.add_done_callback(_on_done)

    def _start_read_handshakes(self, remote_engine_id: EngineId, meta: ReqMeta) -> None:
        """Handshake with every producer DP rank not registered or in flight."""
        host = meta.remote_host
        port = int(meta.remote_handshake_port)
        tp_size = int(meta.tp_size)
        wanted = int(meta.remote_dp_rank or 0)
        _, server_id = read_transfer_id(meta.transfer_id)

        # In dp(prefill)<->dp(decode) communication, all-to-all handshake is required.
        for cur_dp_rank in range(max(int(meta.remote_dp_size), wanted + 1)):
            dp_engine_id = self._engine_name_with_dp(remote_engine_id, cur_dp_rank)
            _, running = self._read_handshakes.get(dp_engine_id, ("", None))
            if running is not None and not running.done():
                continue
            if cur_dp_rank != wanted:
                with self._handshake_lock:
                    if dp_engine_id in self._remote_agents:
                        continue
            future = self._handshake_executor.submit(
                self._execute_handshake, host, port, tp_size, dp_engine_id, cur_dp_rank
            )

            def _on_single_done(f: Future[set[str]], eid=dp_engine_id):
                with self._handshake_lock:
                    try:
                        self._remote_agents[eid] = f.result()
                    except Exception:
                        logger.exception("Handshake with %s failed", eid)

            future.add_done_callback(_on_single_done)
            self._read_handshakes[dp_engine_id] = (server_id, future)

    def _pop_done_transfers(self) -> tuple[set[str], set[str]]:
        """Return the (done, failed) receive request IDs.

        ``_read_blocks`` issues one ``batch_read`` per (layer, chunk group) and
        each carries its own transfer uid, so they complete in any order. A
        request is settled only once none of them is still in flight, and done
        only if every one succeeded.
        """
        done_req_ids: set[str] = set()
        failed_req_ids: set[str] = set()
        failed_peers: set[str] = set()
        with self.moriio_wrapper.lock:
            to_remove = []
            for req_id, status_list in self._recving_transfers.items():
                if not all(s.Succeeded() or s.Failed() for s in status_list):
                    continue
                host, port, peer = self._recving_transfers_callback_addr[req_id]
                failed = [status for status in status_list if status.Failed()]
                if failed:
                    logger.error(
                        "RDMA read failed for req %s: %d of %d transfers "
                        "failed, first: %s (code %s)",
                        req_id,
                        len(failed),
                        len(status_list),
                        failed[0].Message(),
                        failed[0].Code(),
                    )
                    failed_req_ids.add(req_id)
                    failed_peers.add(peer)
                else:
                    done_req_ids.add(req_id)
                # Notify either way: a dropped notify leaves the source blocks held
                # until they expire (`process_pd_completions`).
                # the Decode req_id(request_id) ,Prefill req_id(transfer_id)
                # so we need to use transfer_id to send notify
                self.moriio_wrapper.send_notify(
                    self.request_id_to_transfer_id[req_id], host, port
                )
                to_remove.append(req_id)
            for req_id in to_remove:
                del self._recving_transfers[req_id]
                del self._recving_transfers_callback_addr[req_id]

        for peer in failed_peers:
            self._forget_peer(peer)
        return done_req_ids, failed_req_ids

    def _forget_peer_sessions(self, engine_id: EngineId) -> None:
        """Retire cached sessions for ``engine_id`` (caller holds _handshake_lock)."""
        sessions = self._built_sessions.pop(engine_id, None)
        if sessions is not None:
            self._retired_sessions.append(sessions)
        region_sessions = self._region_sessions.pop(engine_id, None)
        if region_sessions is not None:
            self._retired_sessions.append(region_sessions)
        state_sessions = self._built_state_sessions.pop(engine_id, None)
        if state_sessions is not None:
            self._retired_sessions.append(state_sessions)

    def _forget_peer(self, engine_id: EngineId) -> None:
        """Drop a peer's cached handshake: a transfer to it failed, or it restarted.

        The next request handshakes again, so a peer that restarted on the
        same host and port is used with its new memory registrations.
        """
        with self._handshake_lock:
            if self._remote_agents.pop(engine_id, None) is None:
                return
            self._forget_peer_sessions(engine_id)
            self.remote_moriio_metadata.pop(engine_id, None)
            self.layer_name_to_remote_kv_cache_metadata.pop(engine_id, None)
        logger.warning("Dropped the cached handshake with %s", engine_id)

    def get_finished(self) -> KVConnectorOutput:
        """Return the finished sending, receiving, and failed request IDs.

        Called by the worker each step via ``async_proc_aggregation``.
        """
        if self.is_producer:
            # Before done_sending is read below, so a push that finishes this
            # step releases its blocks this step.
            self._service_write_requests()
        else:
            self._issue_ready_reads()
        done_recving, failed_reads = self._pop_done_transfers()
        for req_id in failed_reads:
            self._hold_failure(req_id)
        failed_recving: set[ReqId] = set()
        if self._awaiting_write or self._write_reports:
            self._collect_write_reports(done_recving, failed_recving)
        if self._held_failures:
            self._report_held_failures(failed_recving)
        if self._failed_before_read:
            failed_recving |= self._failed_before_read
            self._failed_before_read = set()
        if self._verify_kv:
            # Outside _pop_done_transfers so the digests stay off the path
            # that holds the wrapper lock.
            for req_id in done_recving:
                self._verify_completed_recv(req_id)
            for req_id in failed_recving:
                self._discard_write_verify(req_id)
                self._discard_unawaited_write_digests(req_id)
        with self._done_sending_lock:
            done_sending, self.done_sending = self.done_sending, set()
        if not self.is_producer:
            if done_sending:
                logger.warning(
                    "Consumer received %d stale done_sending notifications "
                    "(single-machine port collision?) — discarding: %s",
                    len(done_sending),
                    done_sending,
                )
            done_sending = set()
        return KVConnectorOutput(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )


# ===================================================================
# MoRIIOConnectorScheduler — scheduler-side connector
# ===================================================================


class MoRIIOConnectorMetadata(ConnectorMetadata):
    """A step's snapshot; a producer's state copies (`state_stages`) and expired
    sends (`expired_sends`) ride along."""

    WORK_FIELDS = ConnectorMetadata.WORK_FIELDS + ("state_stages", "expired_sends")

    def __init__(self) -> None:
        super().__init__()
        # seq.id -> (live slot, transfer slot), copied by the runner this step.
        # Keyed by seq.id (`stage_state_for_send`), the same id as
        # `batch.req_ids` and the runner's `_final_chunk_ready`.
        self.state_stages: dict[int, tuple[int, int]] = {}
        # Sends with a staged copy whose source the scheduler took back
        # (`process_pd_completions`): no worker reported them.
        self.expired_sends: set[str] = set()


class MoRIIOConnectorScheduler(KVConnectorSchedulerBase):
    """Scheduler-side KV connector that tracks transfer lifecycle.

    Runs in the scheduler process (not in TP workers).  Responsible for:

    1. Detecting when a request needs remote KV loading.
    2. Building :class:`ConnectorMetadata` to pass to workers.
    3. Populating the response with KV transfer output metadata so the
       proxy can coordinate between prefill and decode instances.
    4. Managing transfer_id <-> request_id mappings.
    """

    def __init__(self, config: Config) -> None:
        kv_transfer_config = config.kv_transfer_config
        self.is_producer = (
            kv_transfer_config.get("kv_role", DEFAULT_KV_ROLE) == "kv_producer"
        )
        set_pd_admission_hooks(self)
        self.handshake_port = get_open_port()
        self.base_handshake_port = kv_transfer_config.get(
            "handshake_port", MoRIIOConstants.DEFAULT_HANDSHAKE_PORT
        )
        self.engine_id = "None"
        self.tp_size = config.tensor_parallel_size
        self.dp_size = config.parallel_config.data_parallel_size
        self.dp_rank = config.parallel_config.data_parallel_rank
        self.host_ip = get_ip()
        self._server_id = config.parallel_config.server_instance_id
        self.block_size = config.kv_cache_block_size
        self.dcp_size = config.decode_context_parallel_size
        # Tokens one block-table entry covers: the unit of a kept prefix.
        self.hash_block_size = hash_block_size_for(self.block_size, self.dcp_size)
        # Whether a receive may skip the prefix this decode holds: an RDMA push
        # does, in the layouts a GPU run of it has covered. A read and the
        # fabric backend receive every block.
        self._push_keeps_prefix = (
            resolve_moriio_mode(kv_transfer_config) == "write"
            and resolve_backend(kv_transfer_config) == "moriio"
            and _layout_keeps_prefix(config)
        )

        # Pending receive requests: req_id -> (Sequence, block_table, state slot)
        self._reqs_need_recv: dict[ReqId, tuple[Any, list[int], int]] = {}
        self._reqs_need_save: dict[ReqId, tuple[Any, list[int]]] = {}

        # Source-block ownership -- see `MooncakeConnectorScheduler` for why
        # the claim is taken in `request_finished` rather than at alloc.
        self._awaiting_send: set[str] = set()
        # Producer: how long a source waits for a consumer to start taking it (0:
        # until it is released), and how long after that it goes back. A transfer
        # asked for just in time starts within the write timeout and has the hold to
        # finish, as its consumer assumes (`_collect_write_reports`); a hold of 0
        # would free the source under it.
        timeout_s = envs.ATOM_PD_SEND_TIMEOUT_S
        hold_s = envs.ATOM_PD_FAILED_WRITE_HOLD_S
        self._source_timeout_s = timeout_s if timeout_s < float("inf") else 0.0
        self._source_drain_s = envs.ATOM_MORIIO_WRITE_TIMEOUT_S + (
            hold_s if hold_s > 0 else 60.0
        )
        # When each claim above ends with no word from a consumer
        # (`time.monotonic`), soonest first (`process_pd_completions`).
        self._source_expiry: dict[str, float] = {}
        # With transfer slots: sends that expired, until the next metadata has the
        # workers forget their staged copies.
        self._expired_sends: set[str] = set()
        # Consumer: receives that ended before they were allocated, until the next
        # metadata has the worker release them on their producer.
        self._reqs_to_release: dict[ReqId, ReqMeta] = {}
        # Producer: state copies into transfer slots, until the next metadata.
        # Keyed by seq.id, not a transfer id (`stage_state_for_send`).
        self._state_stages: dict[int, tuple[int, int]] = {}
        self._has_transfer_slots = config.state_transfer_slots > 0
        if self._has_transfer_slots:
            self.build_connector_meta = self._build_staging_connector_meta

        # Bidirectional transfer_id <-> request_id mapping
        self.request_id_to_transfer_id: dict[ReqId, TransferId] = {}
        self.transfer_id_to_request_id: dict[TransferId, ReqId] = {}

    def get_num_new_matched_tokens(self, seq: Sequence) -> tuple[int, bool]:
        """Check if this sequence needs remote KV prefill.

        Returns:
            ``(num_tokens, needs_async_load)`` where ``needs_async_load``
            is True if the scheduler should defer until KV transfer completes.
        """
        params = seq.kv_transfer_params or {}

        # Every time until `update_state_after_alloc` queues the receive: the
        # scheduler can hold a request back after a yes (a full running set).
        if params.get("do_remote_prefill"):
            return len(seq.prompt_token_ids), True

        return 0, False

    def _same_page_geometry(self, params: dict[str, Any]) -> bool:
        """Whether the producer pages KV like this decode (its advertised
        ``block_size`` and ``dcp_size``): a block offset means nothing between
        tables paged otherwise."""
        return (
            params.get("block_size") == self.block_size
            and params.get("dcp_size") == self.dcp_size
        )

    def pd_receive_block_offset(self, seq, num_blocks, num_cached_blocks):
        """A receive writes every block past the prefix it keeps, or from the
        first when it keeps none: the scheduler gives it private blocks there."""
        params = seq.kv_transfer_params or {}
        if self.is_producer or not params.get("do_remote_prefill"):
            return None
        if self._push_keeps_prefix and self._same_page_geometry(params):
            return num_cached_blocks
        return 0

    def supplies_state(self, seq: Sequence) -> bool:
        """A receive's producer writes each state slot whole (`_register_state`)."""
        params = seq.kv_transfer_params or {}
        return (
            not self.is_producer
            and seq.has_per_req_cache
            and bool(params.get("do_remote_prefill"))
        )

    def build_connector_meta(self) -> ConnectorMetadata:
        """Build a metadata snapshot of pending receive requests.

        The returned object is passed to the worker-side connector
        for RDMA operations.  The internal pending queue is cleared.
        A producer with state transfer slots builds through
        `_build_staging_connector_meta` instead (bound in `__init__`).
        """
        meta = ConnectorMetadata()
        meta.request_id_to_transfer_id = self.request_id_to_transfer_id
        meta.reqs_to_release, self._reqs_to_release = self._reqs_to_release, {}

        for req_id, (req, block_ids, slot) in self._reqs_need_recv.items():
            assert req.kv_transfer_params is not None
            # Ours; the producer's slot came in the params as `remote_slot_index`.
            req.kv_transfer_params["local_slot_index"] = slot
            meta.add_new_req_to_recv(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=req.kv_transfer_params,
            )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Built connector metadata with %d recv requests: %s",
                len(self._reqs_need_recv),
                list(self._reqs_need_recv.keys()),
            )
        self._reqs_need_recv.clear()
        return meta

    def _build_staging_connector_meta(self) -> ConnectorMetadata:
        """A producer's snapshot with its state copies into transfer slots, less
        those of sends already released. A producer receives nothing."""
        meta = MoRIIOConnectorMetadata()
        meta.request_id_to_transfer_id = self.request_id_to_transfer_id
        meta.expired_sends, self._expired_sends = self._expired_sends, set()
        if self._state_stages:
            stages, self._state_stages = self._state_stages, {}
            kept = {}
            for tid, pair in stages.items():
                # A send released before its copy: the release hands the slot back.
                if str(tid) in self._awaiting_send:
                    kept[tid] = pair
            meta.state_stages = kept
        return meta

    def update_state_after_alloc(self, seq: Sequence) -> None:
        """Update internal state after the scheduler allocates blocks for a sequence.

        For the decode (consumer) side, this records the transfer_id <->
        request_id mapping and queues the request for KV loading.
        """
        params = seq.kv_transfer_params or {}

        if not self.is_producer:
            transfer_id = params.get("transfer_id")
            if transfer_id is not None:
                self.transfer_id_to_request_id[transfer_id] = seq.id
                self.request_id_to_transfer_id[seq.id] = transfer_id

        # Decode side: queue for remote KV loading
        if params.get("do_remote_prefill"):
            assert (
                not self.is_producer
            ), "Only the decode (consumer) side handles do_remote_prefill"
            self._reqs_need_recv[seq.id] = (
                seq,
                list(seq.block_table),
                getattr(seq, "state_slot", -1),
            )
            if self._push_keeps_prefix:
                if not self._same_page_geometry(params):
                    logger.warning(
                        "req %s: producer block_size=%r dcp_size=%r, consumer "
                        "%d/%d: the prefix held here is not kept. An older "
                        "producer names neither; else both ends must run the same",
                        seq.id,
                        params.get("block_size"),
                        params.get("dcp_size"),
                        self.block_size,
                        self.dcp_size,
                    )
                # Admission lowered the hit to what the receive keeps
                # (`pd_receive_block_offset`).
                params["num_computed_blocks"] = (
                    seq.num_cached_tokens // self.hash_block_size
                )
            params["do_remote_prefill"] = False
            logger.debug(
                "Queued req %s for remote KV loading (%d blocks)",
                seq.id,
                len(seq.block_table),
            )

    def request_finished(self, seq: Sequence) -> None:
        """Populate KV transfer output metadata when a request completes.

        On the producer side this allows the proxy to forward block info
        to the decode instance.  On the consumer side this cleans up
        the transfer_id mapping, and has the producer release a receive that
        ended before it was allocated.
        """
        if self.is_producer and produced_no_handoff(seq):
            # No send claim protects an abort's blocks from reuse. Never
            # advertise their addresses, including any previous metadata.
            seq.kv_transfer_params_output = None
            return

        # Claim the source blocks -- the metadata below hands the peer their
        # addresses. Gated on `is_producer` alone: unlike mooncake this backend
        # never reads `do_remote_decode` and sends everything it prefills.
        if self.is_producer:
            self._awaiting_send.add(str(seq.id))

        source_id = str(seq.id)
        if self.is_producer and self._source_timeout_s > 0:
            take_by = int(time.time() + self._source_timeout_s)
            source_id = f"{seq.id}.{take_by}"  # `_read_source`
            self._source_expiry[str(seq.id)] = (
                time.monotonic() + self._source_timeout_s + self._source_drain_s
            )

        # Attach output metadata for the proxy to relay
        first_token_id = seq.output_tokens[0] if seq.output_tokens else None
        drafts = getattr(seq, "spec_token_ids", None)
        draft_token_ids = (
            [int(x) for x in drafts] if drafts is not None and len(drafts) else []
        )
        seq.kv_transfer_params_output = {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_block_ids": list(seq.block_table),
            # The slot the push reads this request's state from, held with the
            # blocks until send_finished. -1 for a model without any.
            "remote_slot_index": getattr(seq, "state_slot", -1),
            "remote_engine_id": self.engine_id,
            "remote_host": self.host_ip,
            "remote_port": self.handshake_port,
            "remote_handshake_port": self.base_handshake_port,
            "block_size": self.block_size,
            "dcp_size": self.dcp_size,
            "tp_size": self.tp_size,
            "dp_rank": self.dp_rank,
            "transfer_id": answered_transfer_id(source_id, self._server_id),
            "first_token_id": first_token_id,
            "draft_token_ids": draft_token_ids,
            "prefix_cache_hit_tokens": getattr(seq, "prefix_cache_hit_tokens", 0),
        }

        # Clean up transfer ID mapping on the consumer side
        if not self.is_producer:
            transfer_id = self.request_id_to_transfer_id.pop(seq.id, None)
            if transfer_id is not None:
                self.transfer_id_to_request_id.pop(transfer_id, None)
            dropped = dropped_receive(seq)
            if dropped is not None:
                self._reqs_to_release[seq.id] = dropped

    def has_pending_work(self) -> bool:
        """Whether a metadata build is owed though no step may come: a consumer
        that ran out of requests still releases what it dropped."""
        return bool(self._reqs_to_release)

    def process_pd_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        """Count as sent the sources no consumer took in time.

        A consumer that crashed, or that the router never reached, sends no
        release, and its source would stay held for the life of the producer.
        """
        now = time.monotonic()
        expired: list[str] = []
        for req_id, expires_at in self._source_expiry.items():
            if expires_at > now:
                break
            expired.append(req_id)
        if expired:
            logger.warning(
                "Giving back the KV of %d finished prefill(s) no decode took in time "
                "(ATOM_PD_SEND_TIMEOUT_S): %s",
                len(expired),
                expired[:16],
            )
            output.finished_sending.update(expired)
            if self._has_transfer_slots:
                self._expired_sends.update(expired)
        return output

    def should_defer_free(self, seq: Sequence) -> bool:
        return str(seq.id) in self._awaiting_send

    def stage_state_for_send(self, seq: Sequence, src_slot: int, dst_slot: int):
        """Have the worker copy ``seq``'s state into its transfer slot.

        The scheduler already re-pointed ``seq`` at ``dst_slot``, which
        `request_finished` advertises; the push reads it once the copy landed.
        """
        self._state_stages[seq.id] = (int(src_slot), int(dst_slot))

    def send_finished(self, req_id) -> None:
        self._awaiting_send.discard(str(req_id))
        self._source_expiry.pop(str(req_id), None)

    def source_blocks_released(self, seq: Sequence) -> None:
        """No block-lifetime state remains after the send claim is retired."""


@dataclass(frozen=True)
class _Region:
    """One registered transfer region, as both ends address it.

    ``kind`` is ``"page"`` (indexed by scheduler block) or ``"slot"`` (indexed
    by per-request state slot). ``chunk_bytes`` is a whole number of units, so
    a unit always sits inside a single registered chunk.
    """

    name: str
    kind: str
    base: int
    total: int
    unit: int
    reverse: bool
    chunk_bytes: int

    @classmethod
    def of(cls, name: str, kind: str, region: Any) -> _Region:
        unit = int(region.unit_bytes)
        total = int(region.total_bytes)
        if unit > MAX_RDMA_CHUNK_BYTES:
            raise ValueError(f"region {name}: a {unit} B unit exceeds one RDMA chunk")
        if total % unit:
            raise ValueError(f"region {name}: {total} B is not whole {unit} B units")
        return cls(
            name,
            kind,
            int(region.base_addr),
            total,
            unit,
            bool(region.reverse_indexed),
            (MAX_RDMA_CHUNK_BYTES // unit) * unit,
        )

    @classmethod
    def from_layout(cls, entry: list[Any]) -> _Region:
        name, kind, unit, total, reverse, chunk_bytes = entry
        return cls(name, kind, 0, total, unit, reverse, chunk_bytes)

    def layout(self) -> list[Any]:
        return [
            self.name,
            self.kind,
            self.unit,
            self.total,
            self.reverse,
            self.chunk_bytes,
        ]

    def shape(self) -> tuple[Any, ...]:
        """What the handshake compares. Pool totals may differ."""
        return (self.name, self.kind, self.unit, self.reverse, self.chunk_bytes)

    def chunks(self) -> list[tuple[int, int]]:
        chunks: list[tuple[int, int]] = []
        offset = 0
        for size in KVTransferRegion.chunk_sizes(
            self.total, self.unit, self.chunk_bytes
        ):
            chunks.append((self.base + offset, size))
            offset += size
        return chunks

    def offset(self, index: int) -> int:
        """Byte offset of unit ``index`` in the region."""
        if not 0 <= index < self.total // self.unit:
            raise ValueError(f"region {self.name}: unit {index} is out of range")
        return KVTransferRegion.unit_offset(index, self.total, self.unit, self.reverse)

    def locate(self, index: int) -> tuple[int, int]:
        """``(chunk, offset within chunk)`` of unit ``index``."""
        offset = self.offset(index)
        return offset // self.chunk_bytes, offset % self.chunk_bytes


class _PostFailed:
    """Stands in for the transfers a request could not post."""

    @staticmethod
    def Succeeded() -> bool:
        return False

    @staticmethod
    def Failed() -> bool:
        return True

    @staticmethod
    def Message() -> str:
        return "not every transfer could be posted"

    @staticmethod
    def Code() -> str:
        return "post-failed"


_POST_FAILED = _PostFailed()


def _layout_keeps_prefix(config: Config) -> bool:
    """Whether a push may skip the prefix a decode holds, in this cache layout.

    Only what a GPU run has covered, on a decode without DCP: MLA rows, moved
    layer by layer (Kimi-K3's KDA state beside them goes whole), and
    MiniMax-M3's pool, moved as regions. K and V pools, and other pools moved
    as regions (`_moves_as_regions`: DeepSeek-V4's), receive every block.
    """
    covered = attn_family(
        get_hf_text_config(config.hf_config)
    ).is_mla or _is_minimax_m3_config(config.hf_config)
    return covered and config.decode_context_parallel_size == 1


def _moves_as_regions(kv_caches: dict[str, Any], transfer_tensors: Any) -> bool:
    """Whether the pool registers as regions rather than layer by layer.

    The per-layer path moves each paged layer's K and V, and per-request state
    by slot, so a PAGE region that starts at no layer's K or V would be left
    behind. An all-MHA pool whose PAGE regions reach beyond its K and V (MiniMax-M3's
    fp8 scale planes and indexer keys, say) therefore moves as regions. The decision
    is structural only: which fields and dtypes a model may run here is the model
    config's to admit, against the ``restricts_mha_page_regions`` flag this backend
    declares. A pool with no paged layers has only its regions.

    Raises ``NotImplementedError`` when an MLA layer or per-request state sits beside
    such a region: those move layer by layer, which carries only K and V.
    """
    paged = [c for c in kv_caches.values() if not c.per_request_state]
    if not paged:
        return True
    if transfer_tensors is None:
        return False
    moved = {
        t.data_ptr() for c in paged for t in (c.k_cache, c.v_cache) if t is not None
    }
    unmoved = [
        p.region.semantic_role or f"region {i}"
        for i, p in enumerate(transfer_tensors.pages)
        if p.region.base_addr not in moved
    ]
    if not unmoved:
        return False
    if len(paged) != len(kv_caches) or any(c.v_cache is None for c in paged):
        raise NotImplementedError(
            f"MoRIIO cannot move {len(unmoved)} of this model's PAGE regions, "
            f"e.g. {unmoved[0]}: a model with MLA layers or per-request state "
            "moves layer by layer, which carries only K and V"
        )
    return True


def _zmq_ctx(socket_type: int, addr: str):
    """Context manager for a ZMQ socket with role-appropriate bind semantics.

    ROUTER sockets bind; DEALER/REQ sockets connect.
    """
    return zmq_socket_ctx(addr, socket_type, bind=(socket_type == zmq.ROUTER))
