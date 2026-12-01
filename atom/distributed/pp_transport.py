# SPDX-License-Identifier: MIT
# Pipeline-parallel inter-stage CPU transport.
#
# Each PP stage runs as its own EngineCore process. Three control channels run
# over ZMQ (CPU); the hidden-state tensors themselves go GPU-to-GPU over NCCL
# (see pp_comm.py), never here.
#
#   metadata   (head -> every downstream stage): the scheduled batch to run.
#   completion (last stage -> head):             (req_ids, ScheduledBatchOutput
#                                                or None) once a batch has run
#                                                every stage, so the head owns
#                                                the request lifecycle / next
#                                                step. Sent for every batch that
#                                                produces output or carries
#                                                `pp_completion_ack`.
#   kv_status  (stages -> head):                 KV offload load/save completion
#                                                status, so the head can
#                                                aggregate across all PP stages:
#                                                each downstream stage's poll,
#                                                and where stages push, every
#                                                stage's load terminals.
#                                                Each message also carries when
#                                                the stage sent it, on its
#                                                host's clock, which bounds the
#                                                head's clock there
#                                                (pp_clock.py); a stage with
#                                                nothing to report sends a beacon
#                                                at most once a second.
#
# The objects moved here (ScheduledBatch, ScheduledBatchOutput, KVConnectorOutput)
# are the same ones already pickled to broadcast to workers, so no bespoke wire
# format is needed — pickle round-trips them verbatim.
#
# Bind/connect convention: the RECEIVER binds, the SENDER connects (PUSH/PULL,
# so connect-before-bind is fine; ZMQ queues at the sender).

import logging
import pickle
import threading
import time
from typing import Any

import zmq

from atom.distributed import pp_clock

logger = logging.getLogger("atom")


class PPStageTransport:
    """Per-stage ZMQ endpoints for the head<->downstream metadata/token/kv_status channels.

    Args:
        pp_rank: this stage's index (0 = head).
        pp_size: number of pipeline stages.
        meta_addrs: length pp_size; meta_addrs[s] is the endpoint on which stage
            s RECEIVES metadata from the head (index 0 is unused). The head
            connects a PUSH socket to each downstream endpoint; each downstream
            stage binds a PULL socket to its own endpoint.
        token_addr: endpoint on which the head RECEIVES completions from the
            last stage. The head binds a PULL socket; the last stage connects PUSH.
        kv_status_addr: endpoint on which the head RECEIVES KV offload status:
            every downstream stage's, and where stages push, each stage's load
            terminals (`PPKVStatusPusher`, stage 0's included). The head binds a
            PULL socket; each sender connects a PUSH socket. Empty = disabled.
        ctx: optional shared zmq.Context (one is created if omitted).
    """

    def __init__(
        self,
        pp_rank: int,
        pp_size: int,
        meta_addrs: list[str],
        token_addr: str,
        kv_status_addr: str = "",
        ctx: zmq.Context | None = None,
    ):
        assert pp_size >= 2, "PPStageTransport is only used when pp_size >= 2"
        assert len(meta_addrs) == pp_size
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.is_head = pp_rank == 0
        self.is_last = pp_rank == pp_size - 1
        self._ctx = ctx or zmq.Context.instance()
        self._owns_ctx = ctx is None

        self._meta_send: list[zmq.Socket] = []
        self._meta_recv: zmq.Socket | None = None
        self._token_recv: zmq.Socket | None = None
        self._token_send: zmq.Socket | None = None
        self._kv_status_recv: zmq.Socket | None = None
        self._kv_status_send: zmq.Socket | None = None
        # Head: reports read off the socket (`pump_kv_status`) that
        # `recv_kv_status` has not returned yet.
        self._kv_status_backlog: list[tuple[int, Any]] = []
        # Downstream: when this stage last sent the head a kv_status message.
        self._kv_status_sent_at = float("-inf")

        if self.is_head:
            # One PUSH per downstream stage (metadata fan-out).
            for s in range(1, pp_size):
                sock = self._ctx.socket(zmq.PUSH)
                sock.connect(meta_addrs[s])
                self._meta_send.append(sock)
            # Receive sampled tokens back from the last stage.
            self._token_recv = self._ctx.socket(zmq.PULL)
            self._token_recv.bind(token_addr)
            # Receive KV offload status from all downstream stages.
            if kv_status_addr:
                self._kv_status_recv = self._ctx.socket(zmq.PULL)
                self._kv_status_recv.bind(kv_status_addr)
        else:
            # Receive the scheduled batch from the head.
            self._meta_recv = self._ctx.socket(zmq.PULL)
            self._meta_recv.bind(meta_addrs[pp_rank])
            if self.is_last:
                self._token_send = self._ctx.socket(zmq.PUSH)
                self._token_send.connect(token_addr)
            # Send KV offload status back to the head.
            if kv_status_addr:
                self._kv_status_send = self._ctx.socket(zmq.PUSH)
                self._kv_status_send.connect(kv_status_addr)

    # ---- head side ----------------------------------------------------------
    def send_metadata(self, batch: Any) -> None:
        """Head: broadcast the scheduled batch to every downstream stage."""
        payload = pickle.dumps(batch)
        for sock in self._meta_send:
            sock.send(payload, copy=False)

    def recv_completion(self, timeout_ms: int | None = None) -> Any:
        """Head: block for the last stage's ``(req_ids, output)`` completion.

        ``output`` is the sampled ScheduledBatchOutput, or None for a batch that
        produces none. Returns None on timeout.
        """
        if timeout_ms is not None and not self._token_recv.poll(timeout_ms):
            return None
        return pickle.loads(self._token_recv.recv())

    def recv_kv_status(self, timeout_ms: int = 0) -> list[tuple[int, Any]]:
        """Head: drain all pending KV offload status messages.

        Returns a (possibly empty) list of ``(pp_rank, KVConnectorOutput)``
        tuples, those `pump_kv_status` read first.  Non-blocking by default
        (``timeout_ms=0``); otherwise waits that long for the first report.
        """
        if self._kv_status_recv is None:
            return []
        self._read_kv_status(0 if self._kv_status_backlog else timeout_ms)
        results, self._kv_status_backlog = self._kv_status_backlog, []
        return results

    def pump_kv_status(self) -> None:
        """Head: read the kv_status messages waiting now, without blocking.

        The clock samples they carry bound the head's clock on each stage's
        host, and a save dispatched next is stamped from them (`pp_clock`):
        read before scheduling, a stage's first beacon is in hand before the
        first save. Their reports wait for `recv_kv_status`, in order.
        """
        if self._kv_status_recv is not None:
            self._read_kv_status(0)

    def _read_kv_status(self, timeout_ms: int) -> None:
        deadline = time.monotonic() + timeout_ms / 1000.0
        while self._kv_status_recv.poll(timeout_ms):
            pp_rank, output, boot, sent_at = pickle.loads(self._kv_status_recv.recv())
            # Read once the message is here: `pp_clock.HeadClockBounds.observe`.
            pp_clock.BOUNDS.observe(
                boot, sent_at, time.monotonic(), source=f"PP stage {pp_rank}"
            )
            if output is not None:  # None: a clock beacon only
                self._kv_status_backlog.append((pp_rank, output))
            # A wait is for the first report; a beacon is none.
            timeout_ms = (
                0
                if self._kv_status_backlog
                else max(0, int((deadline - time.monotonic()) * 1000))
            )

    # ---- downstream / last side --------------------------------------------
    def recv_metadata(self, timeout_ms: int | None = None) -> Any:
        """Downstream: block for the head's scheduled batch."""
        if timeout_ms is not None and not self._meta_recv.poll(timeout_ms):
            return None
        return pickle.loads(self._meta_recv.recv())

    def send_kv_status(self, output: Any) -> None:
        """Downstream: send KV offload completion status to the head.

        With this host's boot ID and its clock read before the send, which
        bounds the head's clock here (`pp_clock`). ``output`` None is a beacon
        that carries only that.
        """
        if self._kv_status_send is None:
            return
        sent_at = time.monotonic()
        self._kv_status_send.send(
            pickle.dumps((self.pp_rank, output, pp_clock.boot_id(), sent_at)),
            copy=False,
        )
        self._kv_status_sent_at = sent_at

    def send_clock_beacon(self, interval_s: float = 1.0) -> None:
        """Downstream: a beacon, unless this stage sent the head a kv_status
        message in the last ``interval_s``, so the head's bound on this host's
        clock stays fresh while it has nothing to report."""
        if self._kv_status_send is None:
            return
        if time.monotonic() - self._kv_status_sent_at >= interval_s:
            self.send_kv_status(None)

    def send_completion(self, req_ids: Any, out: Any = None) -> None:
        """Last stage: report a finished batch, with its sampled output if any."""
        assert self._token_send is not None, "send_completion only valid on last stage"
        self._token_send.send(pickle.dumps((tuple(req_ids), out)), copy=False)

    def close(self) -> None:
        for sock in self._meta_send:
            sock.close(linger=0)
        for sock in (
            self._meta_recv,
            self._token_recv,
            self._token_send,
            self._kv_status_recv,
            self._kv_status_send,
        ):
            if sock is not None:
                sock.close(linger=0)
        if self._owns_ctx:
            self._ctx.term()


def stages_push_load_terminals(config) -> bool:
    """PP on the Mooncake Store with one rank a stage: each stage's load threads
    push their terminals to the head (`PPKVStatusPusher`)."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.model_engine.capabilities import pcp_group_size_of

    if config.pipeline_parallel_size < 2:
        return False
    # The head counts one report a stage: one rank cannot stand for its stage.
    if config.tensor_parallel_size * pcp_group_size_of(config) != 1:
        return False
    leaves = KVConnectorFactory.leaf_connectors(config) or ()
    return any(name == "mooncake_store" for name, _ in leaves)


class PPKVStatusPusher:
    """A stage runner's PUSH to the head's kv_status socket: sends what
    `PPStageTransport.send_kv_status` sends, from any thread of the runner."""

    def __init__(self, pp_rank: int, kv_status_addr: str) -> None:
        self.pp_rank = pp_rank
        # The load threads share the socket; a zmq socket is not thread-safe.
        self._lock = threading.Lock()
        self._sock = zmq.Context.instance().socket(zmq.PUSH)
        self._sock.connect(kv_status_addr)

    def try_send(self, output: Any) -> bool:
        """Queue `output` for the head without waiting; False if its pipe is full.

        The same message as `PPStageTransport.send_kv_status`: with this
        host's boot ID and its clock read before the send (`pp_clock`), which
        the head's `_read_kv_status` unpacks from every kv_status message."""
        payload = pickle.dumps(
            (self.pp_rank, output, pp_clock.boot_id(), time.monotonic())
        )
        with self._lock:
            try:
                self._sock.send(payload, zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return False
        return True

    def close(self) -> None:
        with self._lock:
            self._sock.close(linger=1000)
