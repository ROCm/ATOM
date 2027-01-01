# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P->D send process (``ATOM_PD_SEND_PROCESS``): a Mooncake producer stage's send path,
unchanged, in a process of its own over one HIP IPC mapping of the stage's paged pool,
and of its slot regions (a DSpark draft ring) where it has them.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from atom.kv_transfer.disaggregation.pd_producer import (
    STAGING_SLOT_BYTES,
    mooncake_producer_connectors,
    producer_chunked_transfer,
)
from atom.kv_transfer.disaggregation.staging_config import minimax_page_staging
from atom.utils import envs

logger = logging.getLogger("atom")

READY, SAVED, AWAITED, ABORTED, STOP = "ready", "saved", "awaited", "aborted", "stop"
BOUND, DONE, FATAL = "bound", "done", "fatal"
# Spawn to BOUND: the child's imports (25 s cold from NFS on a CPU host), engine,
# staging, warm-up and bind. A child that dies is seen at once (EOF).
BOUND_TIMEOUT_S = 300.0
# The child's HIP context, allocator and kernels: 298-386 MiB measured on MI355X;
# every GPU run used this 1 GiB. Its staging is in the staging reserve.
SEND_PROCESS_RESERVE_BYTES = 1 << 30
# The child's GIL switch interval: a thread an RDMA write or a socket woke takes the
# GIL from a busy holder after this long, not CPython's 5 ms.
SWITCH_INTERVAL_S = 0.001
# How long a stopping send process still sends the notifications handed over:
# under `StageLink.close`'s 5 s wait for it.
NOTIFIER_DRAIN_S = 4.0
# What the stage's config and registration set for the send path; the rest is
# `_init_transfer_state`'s, as in the stage.
STATE_KEYS = (
    "tp_rank", "tp_size", "dp_rank", "dp_size", "pp_rank", "pp_size", "num_hidden_layers",
    "base_handshake_port",
    "block_size", "dcp_size", "_start_layer", "_num_local_layers", "local_ip",
    "protocol", "ib_devices", "_side_channel_port", "num_blocks", "block_len",
    "_per_block_bytes_list", "_block_region_roles", "_block_head_major_runs",
    "_block_unit_specs", "_block_region_consumer_indices", "_fp4_index_layout",
    "_kv_staging_reserve", "_num_send_workers", "_cuda_device", "_transfers_state",
    "_has_slot_regions", "_slot_region_consumer_indices", "_slot_region_tp_segments",
    "_slot_region_tp_replicated",
)  # fmt: skip


def send_process_enabled(config) -> bool:
    """Whether the Mooncake producer of ``config`` sends from a send process; the
    flag on a producer that cannot is refused, not ignored."""
    if not envs.ATOM_PD_SEND_PROCESS:
        return False
    producers = mooncake_producer_connectors(config)
    if not producers:
        return False
    if not minimax_page_staging(config) or any(
        producer_chunked_transfer(c) for c in producers
    ):
        raise RuntimeError(
            "ATOM_PD_SEND_PROCESS serves a MiniMax page-staging Mooncake producer "
            "(ATOM_PD_MINIMAX_LANDING, TP1) without chunked transfer only "
            "(no enable_chunked_transfer, ATOM_PD_EARLY_HANDOFF=0)"
        )
    return True


@dataclass
class SendProcessSpec:
    state: dict[str, Any]
    pool_handle: bytes
    # (region, byte offset from the pool allocation's base, view shape)
    views: list[tuple[int, int, tuple[int, ...]]]
    label: str
    # Per slot region: (its allocation's IPC handle, byte offset from that
    # allocation's base, total bytes, bytes a slot)
    slots: list[tuple[bytes, int, int, int]] = field(default_factory=list)
    num_slots: int = 0


def _ipc_handle(base: int, handles: dict[int, bytes]) -> bytes:
    """``base``'s IPC handle, asked of HIP once per allocation: the send process
    maps a handle once (`_open`), so every region of one allocation must name it
    by the same bytes."""
    from atom.mono.runtime.hip_ipc import get_ipc_handle

    if base not in handles:
        handles[base] = get_ipc_handle(base)
    return handles[base]


def export_views(
    views: dict[int, torch.Tensor], handles: dict[int, bytes] | None = None
) -> tuple[bytes, list]:
    """The IPC handle of the one allocation every view lies in, and each view's
    place in it; ``handles`` keeps one handle per allocation across exports."""
    from atom.mono.runtime.hip_ipc import get_allocation_base

    ends = [(v.data_ptr(), v.data_ptr() + v.numel() - 1) for v in views.values()]
    bases = {get_allocation_base(p) for end in ends for p in end}
    if len(bases) != 1:
        raise RuntimeError(
            "ATOM_PD_SEND_PROCESS needs every staged KV view inside one "
            f"allocation; they touch {len(bases)}"
        )
    (base,) = bases
    placed = [
        (i, v.data_ptr() - base, tuple(v.shape)) for i, v in sorted(views.items())
    ]
    return _ipc_handle(base, {} if handles is None else handles), placed


def export_slot_regions(
    regions, handles: dict[int, bytes] | None = None
) -> list[tuple[bytes, int, int, int]]:
    """Each slot region as (its allocation's IPC handle, offset, total, unit bytes)."""
    from atom.mono.runtime.hip_ipc import get_allocation_base

    handles = {} if handles is None else handles
    placed = []
    for r in regions:
        base = get_allocation_base(r.base_addr)
        if get_allocation_base(r.base_addr + r.total_bytes - 1) != base:
            raise RuntimeError(
                "ATOM_PD_SEND_PROCESS needs each slot region inside one allocation"
            )
        placed.append(
            (
                _ipc_handle(base, handles),
                r.base_addr - base,
                r.total_bytes,
                r.unit_bytes,
            )
        )
    return placed


def start(
    stage, views: dict[int, torch.Tensor], slot_regions=(), num_slots: int = 0
) -> StageLink:
    """Spawn ``stage``'s send process over ``views`` and its ``slot_regions``, and
    wait until it serves."""
    handles: dict[int, bytes] = {}
    handle, placed = export_views(views, handles)
    state = {key: getattr(stage, key) for key in STATE_KEYS}
    return StageLink(
        SendProcessSpec(
            state,
            handle,
            placed,
            f"pd-send-pp{stage.pp_rank}",
            export_slot_regions(slot_regions, handles),
            num_slots,
        )
    )


class StageLink:
    """The stage's end: the child, the relay thread (the only writer to the
    child) and the DONE / FATAL reader (the stage's main thread only)."""

    def __init__(self, spec: SendProcessSpec) -> None:
        from atom.utils import get_mp_context

        ctx = get_mp_context()
        child_in, self._to_child = ctx.Pipe(duplex=False)
        self._from_child, child_out = ctx.Pipe(duplex=False)
        self.label = spec.label
        # Started from the runner's main thread, which PDEATHSIG follows.
        self.proc = ctx.Process(
            target=child_main,
            args=(spec, child_in, child_out),
            name=spec.label,
            daemon=True,
        )
        started = time.monotonic()
        self.proc.start()
        child_in.close()
        child_out.close()
        try:
            self._await_bound(started)
        except BaseException:
            self.proc.kill()
            self.proc.join(5)
            raise
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._error: BaseException | None = None
        self._relay = threading.Thread(
            target=self._relay_loop, name="pd-send-relay", daemon=True
        )
        self._relay.start()

    def _await_bound(self, started: float) -> None:
        if not self._from_child.poll(BOUND_TIMEOUT_S):
            raise RuntimeError(f"{self.label} did not bind within {BOUND_TIMEOUT_S}s")
        try:
            kind, payload = self._from_child.recv()
        except EOFError as exc:
            raise RuntimeError(
                f"{self.label} exited ({self.proc.exitcode}) before it bound"
            ) from exc
        if kind != BOUND:
            raise RuntimeError(f"{self.label} failed to start: {payload}")
        logger.info(
            "%s serves this stage's P->D sends (engine %s), bound %.1fs after spawn",
            self.label,
            payload,
            time.monotonic() - started,
        )

    def saved(self, entries: dict) -> None:
        self._queue.put((SAVED, entries))

    def ready(self, event, req_ids: list) -> None:
        self._queue.put((READY, (event, list(req_ids))))

    def awaited(self, sources) -> None:
        """A PP stage's finished prefills (transfer id -> request): the child
        holds them, and on stage 0 also clocks them (`_await_release`)."""
        self._queue.put((AWAITED, dict(sources)))

    def aborted(self, req_ids) -> None:
        """Behind the SAVED of the same step: the child knows the source."""
        self._queue.put((ABORTED, list(req_ids)))

    def _relay_loop(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get()
                if kind == READY:
                    event, payload = payload
                    # The forward that wrote these pages has completed.
                    event.synchronize()
                self._to_child.send((kind, payload))
                if kind == STOP:
                    return
        except BaseException as exc:  # noqa: BLE001 - raised by poll_done
            self._error = exc

    def poll_done(self) -> set:
        """Transfers released since the last call; raises once the child or the
        relay is gone. The stage's main thread, once per step."""
        if self._error is not None:
            raise RuntimeError(f"{self.label} relay failed") from self._error
        done: set = set()
        try:
            while self._from_child.poll(0):
                kind, payload = self._from_child.recv()
                if kind != DONE:
                    raise RuntimeError(f"{self.label} failed: {payload}")
                done.update(payload)
        except EOFError as exc:
            raise RuntimeError(f"{self.label} exited ({self.proc.exitcode})") from exc
        if not self.proc.is_alive():
            raise RuntimeError(f"{self.label} exited ({self.proc.exitcode})")
        return done

    def close(self) -> None:
        """STOP behind the queued hand-offs, then the child is gone."""
        self._queue.put((STOP, None))
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)


@functools.cache
def stage_class():
    """`SendProcessStage`, built once on first use: the connector needs AITER."""
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

    class SendProcessStage(mc.MooncakeConnector):
        """A Mooncake producer stage whose P->D sends run in its send process: no
        engine, send workers or NIC registration of its own."""

        _send_process: StageLink | None = None

        @classmethod
        def kv_budget_reserve_bytes(cls, config) -> int:
            reserve = super().kv_budget_reserve_bytes(config)
            return reserve + SEND_PROCESS_RESERVE_BYTES

        def _init_transfer_engine(self, ib_device: str) -> None:
            if mc._resolve_matched_rails(
                self.protocol, self.ib_devices, envs.ATOM_MOONCAKE_MATCHED_RAILS
            ):
                raise RuntimeError("ATOM_PD_SEND_PROCESS runs no matched rails")
            # The send process starts the P->D engine; this process needs none.
            self.transfer_engine, self.rpc_port, self.engine_id = None, 0, "pd-send"

        def _make_send_executor(self) -> None:
            return None

        def _register_and_serve(self, tt) -> None:
            """Hand the stage's P->D sends to its send process: staged pages, and
            slot regions (a draft ring) written in place."""
            views = dict(enumerate(tt.block_tensor_views))
            if (
                tt.staging_region is not None
                or tt.swa_block_regions
                or tt.index_staging_region is not None
                or not views
                or len(views) != len(tt.block_regions)
                or not all(
                    v.is_cuda and v.dtype == torch.uint8 and v.is_contiguous()
                    for v in views.values()
                )
            ):
                raise RuntimeError(
                    "ATOM_PD_SEND_PROCESS sends staged PAGE regions and slot "
                    "regions only: no slot staging, window or index staging regions"
                )
            self._send_process = start(self, views, tt.slot_regions, tt.num_slots)

        def record_kv_cache_ready(self, req_ids: list) -> None:
            # Warmup forwards run before register_kv_caches starts the process
            # (the KV pool's provider creates this connector early): nothing to send.
            if self._send_process is None:
                return
            if req_ids:
                # Its relay thread waits on it, then tells the send process.
                event = torch.cuda.Event(blocking=True)
                event.record(torch.cuda.current_stream(self._cuda_device))
                self._send_process.ready(event, req_ids)

        def cache_saved_prefills(self, entries: dict) -> None:
            self._send_process.saved(entries)

        def _await_release(self, sources) -> None:
            # The send process serves the writes and hears the releases, so it
            # keeps the holds and the clock.
            self._send_process.awaited(sources)

        def _abort_unpulled_sends(self, req_ids) -> None:
            # The send process caches the saves, so it retires the source.
            self._send_process.aborted(req_ids)

        def get_finished(self):
            released = self._send_process.poll_done()  # raises once it is gone
            if released:
                with self._completion_lock:
                    self.done_sending.update(released)
            return super().get_finished()

        def close(self) -> None:
            if self._send_process is not None:
                self._send_process.close()
            super().close()

    return SendProcessStage


class ReadyTable:
    """Transfers whose KV the stage reported complete: the newest ``keep``, as
    the stage remembers its expired ready events."""

    def __init__(self, keep: int) -> None:
        self._cv = threading.Condition()
        self._ready: OrderedDict = OrderedDict()
        self._keep = keep

    def mark(self, transfer_ids) -> None:
        with self._cv:
            for tid in transfer_ids:
                self._ready[tid] = None
                self._ready.move_to_end(tid)
            while len(self._ready) > self._keep:
                self._ready.popitem(last=False)
            self._cv.notify_all()

    def wait(self, transfer_id, timeout_s: float) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: transfer_id in self._ready, timeout_s)

    def drop(self, transfer_id) -> None:
        with self._cv:
            self._ready.pop(transfer_id, None)


class Notifier:
    """One thread makes the sends handed to `put`, in the order they came. A send
    that raises is retried once, then dropped (its ``on_drop`` called), as the
    caller's send would have failed; only a failure of the loop itself ends it,
    leaving it in `error`."""

    def __init__(self, send) -> None:
        self._send = send
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self.error: BaseException | None = None
        self.thread = threading.Thread(
            target=self._run, name="pd-send-notifier", daemon=True
        )
        self.thread.start()

    def put(self, addr: str, parts: list, repeat: int = 1, on_drop=None) -> None:
        self._queue.put((addr, parts, repeat, on_drop))

    def close(self, timeout_s: float) -> None:
        """Make the sends already handed over, for at most ``timeout_s``."""
        self._queue.put(None)
        self.thread.join(timeout_s)

    def _run(self) -> None:
        try:
            while (message := self._queue.get()) is not None:
                *send_args, on_drop = message
                # A failed send dropped its socket: the retry connects a new one.
                for attempt in ("retrying", "dropped"):
                    try:
                        self._send(*send_args)
                        break
                    except Exception:
                        logger.exception(
                            "notification to %s failed, %s", send_args[0], attempt
                        )
                else:
                    if on_drop is not None:
                        on_drop()
        except BaseException as exc:
            self.error = exc
            logger.exception("notifier failed: no further notification goes out")


def _connector_class():
    """`SendProcessConnector`, built on first use: the connector needs AITER."""
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

    class SendProcessConnector(mc.MooncakeConnector):
        """The producer half of `MooncakeConnector`, unchanged, in the send
        process: its own engine, staging and notifier, the stage's KV through
        views."""

        @classmethod
        def create(
            cls, state: dict, views: dict, done, slots=(), num_slots: int = 0
        ) -> SendProcessConnector:
            self = object.__new__(cls)  # no TP / DP group in this process
            self.is_producer, self.is_consumer = True, False
            self._init_transfer_state()
            self.__dict__.update(state)
            self._done, self._transfer = done, threading.local()
            self._ready = ReadyTable(mc.KV_CACHE_READY_EXPIRED_MAX)
            if sorted(views) != list(range(len(self._per_block_bytes_list))):
                raise RuntimeError("the send process needs one view per block region")
            self._kv_source_views = views
            self.kv_caches_base_addr = [views[i].data_ptr() for i in sorted(views)]
            self._block_regions = list(
                zip(self.kv_caches_base_addr, self._per_block_bytes_list)
            )
            # (address here, total bytes, bytes a slot) per slot region.
            self._slot_spans = [
                mc.KVTransferRegion(addr, total, unit) for addr, total, unit in slots
            ]
            self._slot_regions = [(r.base_addr, r.unit_bytes) for r in self._slot_spans]
            self._num_slots = num_slots
            return self

        def serve(self) -> threading.Thread:
            """Engine, staging and slot regions (its only registered memory), warm
            gathers, notifier, listener."""
            self._init_transfer_engine(",".join(self.ib_devices))
            device = next(iter(self._kv_source_views.values())).device
            staging = self._alloc_kv_staging(STAGING_SLOT_BYTES, device)
            ptrs, sizes = [], []
            for r in (staging, *self._slot_spans):
                chunks = self._rdma_chunk_sizes(r.total_bytes, r.unit_bytes)
                ptrs += (r.base_addr + np.cumsum([0, *chunks[:-1]])).tolist()
                sizes += chunks
            if self.transfer_engine.batch_register_memory(ptrs, sizes) != 0:
                raise RuntimeError(
                    "the send process could not register its staging and slot regions"
                )
            self._local_metadata = self._make_local_metadata(num_slots=self._num_slots)
            self._warm_gathers()
            # Recorded behind the warm-up gathers, so they ran before this serves.
            self._ready_event = _completed_event(device)
            self._send_executor = self._make_send_executor()
            self._notifier = Notifier(super()._send_on_socket)
            listener = threading.Thread(
                target=self._write_listener, daemon=True, name="mooncake-write-listener"
            )
            listener.start()
            self._await_listener()
            return listener

        def _warm_gathers(self) -> None:
            """Compile the head-cut gathers a TP2/4/8 decode's transfers launch,
            index and output aligned or not, before any transfer arrives."""
            staging = self._kv_staging[0]
            index = torch.zeros(2, dtype=torch.int64, device=staging.device)
            for region, view in self._kv_source_views.items():
                runs = self._block_head_major_runs[region]
                if runs is None:
                    continue
                heads, widths = runs
                src_bytes = self._per_block_bytes_list[region]
                for tp in (t for t in (2, 4, 8) if heads % t == 0 or t % heads == 0):
                    count = max(1, heads // tp)
                    dst_bytes = count * sum(widths)
                    rows = mc.consumer_head_slices(
                        src_bytes, dst_bytes, runs, (count, widths), 0, tp, "warm-up"
                    )
                    plan = mc.GatherLayout.from_slices(src_bytes, dst_bytes, rows)
                    for start, offset in ((0, 0), (1, 0), (0, 4), (1, 4)):
                        mc.gather_units(
                            view,
                            index[start : start + 1],
                            staging[offset : offset + dst_bytes],
                            plan,
                        )

        def _execute_transfer(self, request_data: dict) -> None:
            transfer = self._transfer
            transfer.deadline = request_data.get("_deadline")
            try:
                super()._execute_transfer(request_data)
            finally:
                vars(transfer).clear()

        def _get_kv_cache_ready_event(self, req_id):
            timeout_s = mc.PREFILL_LOOKUP_TIMEOUT
            deadline = self._transfer.deadline
            if deadline is not None:
                timeout_s = min(timeout_s, deadline - time.monotonic())
            if not self._ready.wait(req_id, timeout_s):
                # Raised into `_execute_transfer`, which fails the transfer.
                raise RuntimeError(f"the stage never reported {req_id}'s KV complete")
            return self._ready_event

        def _rdma_write(
            self, target, src_addrs, dst_addrs, sizes, req_id, label, **kwargs
        ):
            spans = [
                (self._kv_staging.data_ptr(), self._kv_staging.numel()),
                *((r.base_addr, r.total_bytes) for r in self._slot_spans),
            ]
            if not all(
                any(lo <= s and s + n <= lo + size for lo, size in spans)
                for s, n in zip(src_addrs, sizes)
            ):
                # The paged KV is registered with no NIC here: only staged slots
                # and slot regions go out.
                raise RuntimeError(f"{label} write for {req_id} is not from staging")
            return super()._rdma_write(
                target, src_addrs, dst_addrs, sizes, req_id, label, **kwargs
            )

        def _drop_ready_event(self, req_id) -> None:
            super()._drop_ready_event(req_id)
            self._ready.drop(req_id)

        def _send_on_socket(
            self, addr: str, parts: list, repeat: int = 1, on_drop=None
        ) -> None:
            # Queued: no send worker or listener waits on a socket or its lock.
            self._notifier.put(addr, parts, repeat, on_drop)

        def _send_to_stage(self, pp_rank: int, parts: list, keep: bool = False) -> None:
            # The queued send cannot raise here: a kept message's final drop puts
            # it in the outbox, which the write listener sends again.
            def on_drop() -> None:
                with self._completed_prefills_lock:
                    self._unpulled.outbox.append((pp_rank, parts))

            path = self._stage_listener_path(pp_rank)
            self._send_on_socket(path, parts, on_drop=on_drop if keep else None)

        def _mark_done_sending(self, transfer_id) -> None:
            self._done(transfer_id)

    return SendProcessConnector


def _completed_event(device: torch.device):
    """A long-complete event: what the send path waits on once READY came."""
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    event.synchronize()
    return event


def _open(handle: bytes, opened: dict[bytes, int]) -> int:
    """``handle``'s base here, mapped once per process."""
    from atom.mono.runtime.hip_ipc import open_ipc_handle

    if handle not in opened:
        opened[handle] = open_ipc_handle(handle)
    return opened[handle]


def _open_slot_regions(spec: SendProcessSpec, opened: dict[bytes, int]) -> list:
    """The stage's slot regions as (address here, total bytes, bytes a slot)."""
    return [
        (_open(handle, opened) + offset, total, unit)
        for handle, offset, total, unit in spec.slots
    ]


def _open_views(
    spec: SendProcessSpec, opened: dict[bytes, int] | None = None
) -> dict[int, torch.Tensor]:
    """The stage's staged KV views, over one IPC mapping of its paged pool."""
    base = _open(spec.pool_handle, {} if opened is None else opened)
    device = torch.device("cuda", spec.state["_cuda_device"])
    return {
        region: _device_view(base + offset, shape, device)
        for region, offset, shape in spec.views
    }


def _device_view(address: int, shape, device: torch.device) -> torch.Tensor:
    from atom.mono.runtime.uncached import DeviceBytes

    nbytes = math.prod(shape)
    return torch.as_tensor(DeviceBytes(address, nbytes), device=device).view(shape)


class _LogPrefix(logging.Filter):
    def __init__(self, prefix: str) -> None:
        super().__init__()
        self._prefix = prefix

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = f"{self._prefix} {record.msg}"
        return True


def child_main(spec: SendProcessSpec, from_stage, to_stage) -> None:
    """The send process: serve the stage's transfers until STOP, EOF or a fault."""
    from atom.process_env import setup_pd_send_process
    from atom.utils import enable_orphan_reaping, set_process_title

    enable_orphan_reaping()  # first: a dead stage takes this process with it
    set_process_title(spec.label)
    logger.addFilter(_LogPrefix(f"[pd-send pp{spec.state['pp_rank']}]"))
    lock = threading.Lock()

    def report(kind: str, payload) -> None:
        with lock:
            to_stage.send((kind, payload))

    sys.setswitchinterval(SWITCH_INTERVAL_S)
    started = time.monotonic()
    try:
        # Before `serve` builds Mooncake's engine, which reads MC_* then.
        child_env = setup_pd_send_process(envs.ATOM_PD_SEND_CHILD_ENV)
        if child_env:
            logger.info("ATOM_PD_SEND_CHILD_ENV set %s", child_env)
        torch.cuda.set_device(spec.state["_cuda_device"])
        opened: dict[bytes, int] = {}
        views = _open_views(spec, opened)
        connector = _connector_class().create(
            spec.state,
            views,
            lambda tid: report(DONE, [tid]),
            _open_slot_regions(spec, opened),
            spec.num_slots,
        )
        listener = connector.serve()
    except BaseException as exc:
        logger.exception("failed to start")
        try:
            report(FATAL, repr(exc))
        finally:
            os._exit(1)
    logger.info("set up in %.1fs after its imports", time.monotonic() - started)
    report(BOUND, connector.engine_id)

    def watch_listener() -> None:
        listener.join()
        report(FATAL, f"write listener exited: {connector._listener_error!r}")

    def watch_notifier() -> None:
        connector._notifier.thread.join()
        if connector._notifier.error is not None:  # not a `close`
            report(FATAL, f"notifier exited: {connector._notifier.error!r}")

    for watch in (watch_listener, watch_notifier):
        threading.Thread(target=watch, name="pd-send-watch", daemon=True).start()
    _follow_stage(connector, from_stage)
    # A write-done handed over before the STOP still reaches its decode.
    drain_until = time.monotonic() + NOTIFIER_DRAIN_S
    connector._notifier.close(NOTIFIER_DRAIN_S)
    if not connector._notifier.thread.is_alive():  # no thread uses its sockets now
        # A send only queued its message; closing with a linger writes it out.
        linger_ms = max(0, int((drain_until - time.monotonic()) * 1000))
        connector.zmq_context.destroy(linger=linger_ms)
    os._exit(0)


def _follow_stage(connector, from_stage) -> None:
    """Apply the stage's READY, SAVED, AWAITED and ABORTED until STOP or the
    stage is gone."""
    while True:
        try:
            kind, payload = from_stage.recv()
        except EOFError:
            return
        if kind == READY:
            connector._ready.mark(payload)
        elif kind == SAVED:
            connector.cache_saved_prefills(payload)
        elif kind == AWAITED:
            connector._await_release(payload)
        elif kind == ABORTED:
            connector._abort_unpulled_sends(payload)
        else:
            return
