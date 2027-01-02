# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MoRIIO KV connector over the GPU scale-up fabric (``moriio_fabric``).

Registered as an internal backend resolved from ``moriio`` when
``moriio_backend`` is ``"fabric"`` (see
:func:`atom.kv_transfer.disaggregation.moriio.settings.resolve_backend`).
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from typing import Any, NamedTuple

import torch

from atom.config import Config
from atom.kv_transfer.disaggregation.moriio.fabric import (
    FabricPoolMemory,
    build_page_batch,
    pool_span,
)
from atom.kv_transfer.disaggregation.moriio.moriio_common import (
    _MORIIO_AVAILABLE,
    MoRIIOAgentMetadata,
)
from atom.kv_transfer.disaggregation.moriio.moriio_connector import (
    MoRIIOConnector,
    _Region,
    _select_sum,
    _weighted_sum,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    EngineId,
    KVConnectorOutput,
    ReqId,
    ReqMeta,
)
from atom.kv_transfer.disaggregation.write_fence import record_stream_fence
from atom.utils import envs

if _MORIIO_AVAILABLE:
    from mori.io import BackendType, FabricBackendConfig

    from atom.utils.mori_fabric import wrap_device_ptr

logger = logging.getLogger("atom")

# Producer write thread: how long it waits for the next WRITE_REQ while pushes
# or handshakes are in flight (their poll interval) and while none is (which
# also bounds how long `close` waits for an idle thread).
_WRITE_POLL_BUSY_S = 0.0005
_WRITE_POLL_IDLE_S = 0.05


class _FabricTransferStats(NamedTuple):
    posted_at: float
    num_bytes: int
    num_blocks: int
    num_segments: int


def _vpod_label(mem: Any) -> str:
    return f"{mem.vpod_ppod_id}/{mem.vpod_id}" if mem.vpod_ppod_id else str(mem.vpod_id)


class MoRIIOFabricConnector(MoRIIOConnector):
    """Worker-side MoRIIO connector over the GPU scale-up fabric."""

    _write_protocol_name: str = "FABRIC"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # Fabric pool layout: the one registered buffer's descriptor, its PAGE
        # and SLOT regions, and each region's offset in that buffer.
        self._cuda_device: int | None = None
        self._pool_memory = FabricPoolMemory()
        self._page_desc: bytes | None = None
        self._page_regions: list[_Region] = []
        self._page_offsets: list[int] = []
        self._page_views: list[Any] = []
        self._slot_views: list[Any] = []
        self._has_fabric_slots: bool = False
        self._page_sessions: dict[EngineId, tuple[Any, list[_Region], list[int]]] = {}
        # Peers refused at handshake time (mismatched layout, RDMA peer,
        # cross-vPOD) mapped to ``(reason, expires_at)`` so consecutive
        # requests refuse immediately without re-handshaking while restarted
        # peers recover once the cooldown expires.
        self._incompatible_peers: dict[EngineId, tuple[str, float]] = {}
        self._transfer_stats: bool = envs.ATOM_MORIIO_TRANSFER_STATS
        # ATOM_MORIIO_VERIFY on the consumer: each pushed request's destination
        # (blocks, slot), and the producer's source PAGE + SLOT digests.
        self._verify_page_dst: dict[ReqId, tuple[list[int], int]] = {}
        self._write_page_digests: dict[ReqId, list[int]] = {}
        # Consumer receive fence: each step's receives wait behind one CUDA
        # event recorded on the runner's compute stream so an in-flight forward
        # of a freed block or STATE slot finishes before the producer pushes.
        self._gated_recvs: deque[tuple[Any, list[tuple[ReqId, ReqMeta]]]] = deque()
        # Producer: the thread serving WRITE_REQs (`_serve_writes`), and the
        # error it stopped on, raised by the next `get_finished`.
        self._write_thread: threading.Thread | None = None
        self._write_thread_stop = threading.Event()
        self._write_thread_error: BaseException | None = None

    def _create_backend(self, kv_transfer_config: dict) -> None:
        # FABRIC only, never RDMA next to it: mori would pick RDMA for any peer
        # FABRIC cannot reach and the transfer would quietly leave the fabric.
        num_streams = int(kv_transfer_config.get("fabric_num_streams", 64))
        num_events = int(kv_transfer_config.get("fabric_num_events", 64))
        self.moriio_wrapper.set_backend_type(
            BackendType.FABRIC, FabricBackendConfig(num_streams, num_events)
        )
        logger.info(
            "FabricBackendConfig: streams=%d, events=%d, transfer_mode=%s",
            num_streams,
            num_events,
            self.transfer_mode,
        )

    def kv_pool_memory(self, config: Any, rank: int) -> FabricPoolMemory:
        """Keep the KV pool in fabric-exportable memory."""
        return self._pool_memory

    def register_kv_caches(
        self,
        kv_caches: dict[str, Any],
        transfer_tensors: Any = None,
        num_blocks: int | None = None,
    ) -> None:
        """Register every PAGE and SLOT region as one fabric buffer and start
        the listener.

        The regions all live in the paged KV pool (``kv_pool_memory``), which
        is registered once; each region is then addressed by its offset in the
        pool, and the peer gets the regions' layout and offsets in the
        handshake. mori maps a peer's whole allocation per registered
        descriptor, so one descriptor keeps it to one mapping per peer.
        """
        self.kv_caches = kv_caches
        tt = transfer_tensors
        pages = list(tt.pages) if tt is not None else []
        if not pages:
            raise NotImplementedError(
                "moriio_backend fabric moves PAGE regions, and this model "
                "publishes none"
            )
        if any(c.per_request_state for c in kv_caches.values()) or tt.swa_block_regions:
            raise NotImplementedError(
                "moriio_backend fabric moves PAGE and slot_regions only, and this "
                "model also keeps per-request state outside them"
            )
        regions = [page.region for page in pages]
        # A request's STATE slot (DeepSeek-V4.1): one unit per region, moved
        # from the producer's slot to the consumer's in the same batch.
        slots = list(tt.slot_regions)
        if any(region.reverse_indexed for region in regions + slots):
            raise NotImplementedError(
                "moriio_backend fabric addresses PAGE blocks and slots forward only"
            )
        base, size = pool_span(
            [(r.base_addr, r.total_bytes) for r in regions + slots],
            self._pool_memory.pool_range,
        )
        device = pages[0].view.device
        self._cuda_device = int(device.index)
        desc = self.moriio_wrapper.register_local_buffer(base, size, self._cuda_device)
        mem = self.moriio_wrapper.get_unpack_memory_metadata(desc)
        if not mem.fabric_handle:
            reason_suffix = f" ({mem.fabric_reason})" if mem.fabric_reason else ""
            raise RuntimeError(
                f"the KV pool at {base:#x} ({size} B) has no fabric "
                f"handle{reason_suffix}, so FABRIC cannot move it: it was not "
                "allocated in fabric memory "
                "(MoRIIOFabricConnector.kv_pool_memory, or the pool another "
                "sub-connector provides), or the device cannot export fabric "
                "memory"
            )
        vpod = mem.vpod_id
        self._page_desc = desc
        # PAGE regions first, then SLOT regions: `_page_views` and `_slot_views`
        # align with `_page_regions` in order for verify digests.
        self._page_regions = [
            _Region.of(f"page.{i}.{r.semantic_role}", "page", r)
            for i, r in enumerate(regions)
        ] + [
            _Region.of(f"slot.{i}.{r.semantic_role}", "slot", r)
            for i, r in enumerate(slots)
        ]
        self._page_offsets = [int(r.base_addr) - base for r in regions + slots]
        self._has_fabric_slots = bool(slots)
        self._page_views = [page.view for page in pages]
        self._slot_views = (
            [
                wrap_device_ptr(
                    int(r.base_addr),
                    int(r.total_bytes),
                    device,
                    keepalive=pages[0].view,
                ).view(-1, int(r.unit_bytes))
                for r in slots
            ]
            if self._verify_kv
            else []
        )
        self.num_blocks = int(tt.num_blocks if num_blocks is None else num_blocks)
        self.block_len = self.kv_cache_block_size
        logger.info(
            "MoRIIO fabric: registered %d PAGE regions (%d B per block) and %d "
            "SLOT regions (%d B per slot) as one buffer of %.2f GiB at %#x, %d "
            "blocks, vPOD %d",
            len(regions),
            sum(r.unit for r in self._page_regions if r.kind == "page"),
            len(slots),
            sum(r.unit for r in self._page_regions if r.kind == "slot"),
            size / (1 << 30),
            base,
            self.num_blocks,
            vpod,
        )
        metadata = MoRIIOAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.moriio_wrapper.get_agent_metadata(),
            num_blocks=self.num_blocks,
            block_len=self.block_len,
            attn_backend_name="aiter",
            region_layout=json.dumps([r.layout() for r in self._page_regions]),
            page_desc=desc,
            page_offsets=self._page_offsets,
        )
        if self.is_producer:
            self._write_thread = threading.Thread(
                target=self._serve_writes,
                args=(self._cuda_device,),
                daemon=True,
                name="moriio-write-worker",
            )
            self._write_thread.start()
        self._start_handshake_listener(metadata)

    def _serve_writes(self, device: int) -> None:
        """Producer write thread: take each WRITE_REQ as it arrives and run
        `_service_write_requests`, which the base connector runs from
        `get_finished` on the worker loop, so building, posting and polling
        pushes and sending WRITE_DONE stay out of the step and the DP
        `_sync_dp_state` after it. From here on this thread alone touches the
        pending and sending pushes and the wrapper's ZMQ sockets."""
        try:
            torch.cuda.set_device(device)
            while not self._write_thread_stop.is_set():
                busy = self._pending_writes or self._sending_writes
                try:
                    request = self._write_requests.get(
                        timeout=_WRITE_POLL_BUSY_S if busy else _WRITE_POLL_IDLE_S
                    )
                except queue.Empty:
                    request = None
                if request is not None and self._is_valid_write_request(request):
                    self._accept_write_request(request)
                self._service_write_requests()
        except BaseException as exc:
            logger.exception("MoRIIO fabric write thread stopped on an error")
            self._write_thread_error = exc

    def _registered_cuda_device(self) -> int:
        if self._cuda_device is None:
            raise RuntimeError(
                "MoRIIOFabricConnector: register_kv_caches must run before "
                "fabric transfers"
            )
        return self._cuda_device

    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        """Start moving the KV of every pending receive request behind a step
        stream fence."""
        if self.is_producer:
            return
        self._start_gated_recvs()
        if not metadata.reqs_to_recv:
            return
        logger.debug("Starting KV load for %d requests", len(metadata.reqs_to_recv))
        fence = record_stream_fence(self._registered_cuda_device())
        for req_id, meta in metadata.reqs_to_recv.items():
            self.request_id_to_transfer_id[req_id] = (
                metadata.request_id_to_transfer_id.get(req_id, meta.transfer_id)
            )
        if not self._gated_recvs and fence.query():
            for req_id, meta in metadata.reqs_to_recv.items():
                self._request_write(req_id, meta)
        else:
            self._gated_recvs.append((fence, list(metadata.reqs_to_recv.items())))

    def _start_gated_recvs(self) -> None:
        """Dispatch queued step batches whose preceding GPU forwards finished."""
        while self._gated_recvs and self._gated_recvs[0][0].query():
            _, batch = self._gated_recvs.popleft()
            for req_id, meta in batch:
                self._request_write(req_id, meta)

    def get_finished(self) -> KVConnectorOutput:
        if self.is_producer:
            # `_serve_writes` serves the pushes; report the finished ones.
            if self._write_thread_error is not None:
                raise RuntimeError(
                    "the MoRIIO fabric write thread stopped"
                ) from self._write_thread_error
            with self._done_sending_lock:
                done_sending, self.done_sending = self.done_sending, set()
            return KVConnectorOutput(finished_sending=done_sending)
        self._start_gated_recvs()
        output = super().get_finished()
        for req_id in output.finished_recving:
            self.request_id_to_transfer_id.pop(req_id, None)
        for req_id in output.failed_recving:
            self.request_id_to_transfer_id.pop(req_id, None)
        return output

    def _rejects_write_request(
        self,
        req_id: ReqId,
        src_slot: int,
        dst_slot: int,
        raw_remote_tp: int,
    ) -> bool:
        """Refuse fabric transfers with mismatched TP or a missing STATE slot."""
        if raw_remote_tp != self.tp_size:
            logger.error(
                "req %s: moriio_backend fabric needs equal TP (producer %d, "
                "consumer %d); refusing transfer",
                req_id,
                raw_remote_tp,
                self.tp_size,
            )
            return True
        if self._has_fabric_slots and (dst_slot < 0 or src_slot < 0):
            logger.error(
                "req %s: the fabric layout carries a STATE slot, but the "
                "transfer names slot %d <-> %d; refusing to move the KV "
                "without it",
                req_id,
                dst_slot,
                src_slot,
            )
            return True
        return False

    def _record_write_verify(
        self, req_id: ReqId, dst: list[int], dst_slot: int
    ) -> None:
        self._verify_page_dst[req_id] = (dst, dst_slot)

    def _discard_write_verify(self, req_id: ReqId) -> None:
        self._verify_page_dst.pop(req_id, None)

    def _verify_completed_recv(self, req_id: ReqId) -> None:
        """Compare destination PAGE blocks and SLOT bytes with the producer's
        source digests."""
        entry = self._verify_page_dst.pop(req_id, None)
        with self._write_reports_lock:
            source = self._write_page_digests.pop(req_id, None)
        if entry is None:
            logger.error(
                "[moriio-verify] req %s: missing recorded fabric destination for "
                "completed recv",
                req_id,
            )
            return
        if source is None:
            logger.error(
                "[moriio-verify] req %s: the producer sent no fabric digests", req_id
            )
            return
        dst, dst_slot = entry
        landed = self._region_digests(dst, dst_slot)
        if len(landed) != len(source):
            logger.error(
                "[moriio-verify] req %s: producer sent %d fabric region digests, "
                "expected %d (%d blocks, slot %d) -- decode will attend over KV "
                "or state that is not the prompt's",
                req_id,
                len(source),
                len(landed),
                len(dst),
                dst_slot,
            )
            return
        differ = [i for i, (a, b) in enumerate(zip(landed, source)) if a != b]
        if differ:
            logger.error(
                "[moriio-verify] req %s: %d of %d fabric regions (%d blocks, "
                "slot %d) differ from the producer's (first %s: %d, producer "
                "%d) -- decode will attend over KV or state that is not the "
                "prompt's",
                req_id,
                len(differ),
                len(landed),
                len(dst),
                dst_slot,
                self._page_regions[differ[0]].name,
                landed[differ[0]],
                source[differ[0]],
            )
        else:
            logger.info(
                "[moriio-verify] req %s: all %d fabric regions (%d blocks, "
                "slot %d) match the producer",
                req_id,
                len(landed),
                len(dst),
                dst_slot,
            )

    def _discard_unawaited_write_digests(self, req_id: ReqId) -> None:
        with self._write_reports_lock:
            self._write_page_digests.pop(req_id, None)

    def _record_write_done_digests(self, req_id: ReqId, report: dict[str, Any]) -> None:
        page_digests = report.get("page_digests")
        if page_digests is not None:
            self._write_page_digests[req_id] = page_digests

    def _execute_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_dp_rank: int = 0,
    ) -> set[str]:
        agents = super()._execute_handshake(
            host, port, remote_tp_size, expected_engine_id, remote_dp_rank
        )
        try:
            self._get_or_build_page_session(expected_engine_id)
        except BaseException as exc:
            with self._handshake_lock:
                if isinstance(exc, (ValueError, RuntimeError)):
                    self._incompatible_peers[expected_engine_id] = (
                        str(exc),
                        time.monotonic() + self._handshake_timeout_s,
                    )
                self.remote_moriio_metadata.pop(expected_engine_id, None)
                self.layer_name_to_remote_kv_cache_metadata.pop(
                    expected_engine_id, None
                )
            raise
        return agents

    def _write_target_ready(self, request: dict[str, Any]) -> bool | None:
        if not self._incompatible_peers:
            return super()._write_target_ready(request)
        engine_id = self._write_engine_id(request)
        reason: str | None = None
        with self._handshake_lock:
            now = time.monotonic()
            expired = [
                eid for eid, (_, exp) in self._incompatible_peers.items() if exp <= now
            ]
            for eid in expired:
                self._incompatible_peers.pop(eid, None)
            if engine_id not in self._write_handshakes:
                entry = self._incompatible_peers.get(engine_id)
                if entry is not None:
                    reason = entry[0]
            if reason is None:
                return super()._write_target_ready(request)
        logger.error(
            "transfer %s: peer %s is incompatible (%s); refusing without "
            "re-handshaking",
            request["transfer_id"],
            engine_id,
            reason,
        )
        return False

    def _get_or_build_page_session(
        self, engine_id: str
    ) -> tuple[Any, list[_Region], list[int]]:
        """The (local pool, remote pool) FABRIC session, the peer's PAGE and
        SLOT regions (checked against ours) and their offsets in its pool."""
        with self._handshake_lock:
            cached = self._page_sessions.get(engine_id)
            if cached is not None:
                return cached
            remote = self.remote_moriio_metadata[engine_id]
        if remote.page_desc is None or remote.page_offsets is None:
            raise ValueError(
                f"{engine_id} advertised no PAGE layout; both ends need "
                "moriio_backend fabric"
            )
        regions = self._remote_regions(engine_id, self._page_regions, remote)
        if len(remote.page_offsets) != len(regions):
            raise ValueError(
                f"{engine_id} advertised {len(remote.page_offsets)} page_offsets "
                f"for {len(regions)} regions"
            )
        if remote.page_desc == self._page_desc:
            raise ValueError(
                f"{engine_id} advertised our own PAGE descriptor; every "
                "transfer would copy this rank onto itself"
            )
        unpack = self.moriio_wrapper.get_unpack_memory_metadata
        local_mem = unpack(self._page_desc)
        remote_mem = unpack(remote.page_desc)
        if not remote_mem.fabric_handle:
            reason_suffix = (
                f" ({remote_mem.fabric_reason})" if remote_mem.fabric_reason else ""
            )
            raise RuntimeError(
                f"{engine_id}'s KV pool has no fabric handle{reason_suffix}"
            )
        with torch.cuda.device(self._registered_cuda_device()):
            session = self.moriio_wrapper.build_session(local_mem, remote_mem)
        if session is None:
            remote_vpod = _vpod_label(remote_mem)
            local_vpod = _vpod_label(local_mem)
            raise RuntimeError(
                f"no FABRIC session to {engine_id} "
                f"(vPOD {remote_vpod}, ours {local_vpod}): "
                "the peer is outside this vPOD or its pool cannot be imported"
            )
        entry = (session, regions, list(remote.page_offsets))
        with self._handshake_lock:
            self._page_sessions[engine_id] = entry
        num_pages = sum(1 for r in regions if r.kind == "page")
        logger.info(
            "MoRIIO fabric: session to %s over %d PAGE and %d SLOT regions",
            engine_id,
            num_pages,
            len(regions) - num_pages,
        )
        return entry

    def _write_blocks(self, request: dict[str, Any], engine_id: str) -> list[Any]:
        """Push every PAGE region's source blocks (and every SLOT region's
        source slot) into the consumer's, as one batch."""
        dst = [int(b) for b in request["dst_block_ids"]]
        src = [int(b) for b in request["src_block_ids"]]
        self._source_covers(f"transfer {request['transfer_id']}", dst, src)
        src = src[: len(dst)]
        decode_tp_size = int(request.get("decode_tp_size") or 0)
        if decode_tp_size != self.tp_size:
            raise ValueError(
                f"transfer {request['transfer_id']}: moriio_backend fabric needs "
                f"equal TP (producer {self.tp_size}, consumer {decode_tp_size})"
            )
        session, regions, offsets = self._get_or_build_page_session(engine_id)
        src_slot = int(request.get("src_slot_index", -1))
        dst_slot = int(request.get("dst_slot_index", -1))
        l_offs, r_offs, sizes = build_page_batch(
            self._page_regions,
            regions,
            self._page_offsets,
            offsets,
            src,
            dst,
            local_slot=src_slot,
            remote_slot=dst_slot,
        )
        if self._verify_kv:
            request["page_digests"] = self._region_digests(src, src_slot)
        if not sizes.size:
            return []
        posted_at = time.monotonic() if self._transfer_stats else 0.0
        # mori's binding fills a vector from any sequence of ints, under the
        # GIL. A memoryview is one without a list built of the array first, which
        # takes as long again: a push can have hundreds of thousands of segments.
        status = self.moriio_wrapper.write_remote_data_status(
            memoryview(sizes), memoryview(l_offs), memoryview(r_offs), session
        )
        if self._transfer_stats:
            request["_page_stats"] = _FabricTransferStats(
                posted_at=posted_at,
                num_bytes=int(sizes.sum()),
                num_blocks=len(dst),
                num_segments=len(sizes),
            )
        return [status]

    def _accept_write_request(self, request: dict[str, Any]) -> None:
        if self._transfer_stats:
            request["_accepted_at"] = time.monotonic()
        super()._accept_write_request(request)

    def _build_write_done_report(
        self, request: dict[str, Any], ok: bool
    ) -> dict[str, Any]:
        report = super()._build_write_done_report(request, ok)
        if ok and "page_digests" in request:
            report["page_digests"] = request["page_digests"]
        return report

    def _finish_write(self, request: dict[str, Any], ok: bool) -> None:
        if self._transfer_stats:
            stats: _FabricTransferStats | None = request.get("_page_stats")
            if stats is not None:
                self._log_transfer_stats(
                    int(request["transfer_id"]),
                    ok,
                    stats,
                    stats.posted_at - request["_accepted_at"],
                )
        super()._finish_write(request, ok)
        if not self._sending_writes and self._retired_sessions:
            self._retired_sessions.clear()

    def _log_transfer_stats(
        self,
        transfer_id: Any,
        ok: bool,
        stats: _FabricTransferStats,
        waited_s: float,
    ) -> None:
        transfer_ms = (time.monotonic() - stats.posted_at) * 1e3
        logger.info(
            "MoRIIO transfer stats: transfer_id=%s protocol=fabric-write ok=%s "
            "blocks=%d bytes=%d wait_ms=%.3f transfer_ms=%.3f GBps=%.1f "
            "segments=%d tp_rank=%d",
            transfer_id,
            ok,
            stats.num_blocks,
            stats.num_bytes,
            waited_s * 1e3,
            transfer_ms,
            stats.num_bytes / max(transfer_ms, 1e-6) / 1e6,
            stats.num_segments,
            self.tp_rank,
        )

    def _region_digests(self, block_ids: list[int], slot_index: int = -1) -> list[int]:
        """Bounded-memory weighted digest of ``block_ids`` in each PAGE region
        and ``slot_index`` in each SLOT region, in ``self._page_regions``
        order."""
        idx = torch.as_tensor(
            block_ids, dtype=torch.int64, device=self._page_views[0].device
        )
        sums = [_select_sum(view, idx) for view in self._page_views]
        if self._has_fabric_slots:
            for view in self._slot_views:
                sums.append(
                    _weighted_sum(view[slot_index].reshape(-1).view(torch.uint8))
                )
        return torch.stack(sums).tolist()

    def _forget_peer_sessions(self, engine_id: EngineId) -> None:
        page_session = self._page_sessions.pop(engine_id, None)
        if page_session is not None:
            self._retired_sessions.append(page_session[0])

    def close(self) -> None:
        """Synchronize GPU work and release fabric sessions and registrations
        before the KV pool's ``fabric_free`` runs on teardown, once the write
        thread has finished its pass."""
        if self._write_thread is not None:
            self._write_thread_stop.set()
            self._write_thread.join()
        self._gated_recvs.clear()
        self._handshake_executor.shutdown(wait=True, cancel_futures=True)
        if self._cuda_device is not None:
            try:
                torch.cuda.synchronize(self._cuda_device)
            except Exception:
                logger.exception(
                    "MoRIIO fabric: device %d sync failed during close",
                    self._cuda_device,
                )
        with self._handshake_lock:
            self._page_sessions.clear()
            self._retired_sessions.clear()
        self.moriio_wrapper.deregister_local_buffers()
        self.moriio_wrapper.shutdown()
        self._slot_views.clear()
        self._page_views.clear()
