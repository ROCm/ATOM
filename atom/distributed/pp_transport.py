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
#                                                `pp_completion_ack` (with
#                                                ATOM_PP_RUNNER_REPORTS: by the
#                                                runner, `PPReporter`).
#   kv_status  (stages -> head):                 KV offload load/save completion
#                                                status, so the head can
#                                                aggregate across all PP stages:
#                                                each downstream stage's poll
#                                                (or its runner's push,
#                                                `PPKVStatusPush`),
#                                                and where stages push, every
#                                                stage's load terminals.
#
# The objects moved here (ScheduledBatch, ScheduledBatchOutput, KVConnectorOutput)
# are the same ones already pickled to broadcast to workers, so no bespoke wire
# format is needed — pickle round-trips them verbatim.
#
# Bind/connect convention: the RECEIVER binds, the SENDER connects (PUSH/PULL,
# so connect-before-bind is fine; ZMQ queues at the sender).

import logging
import os
import pickle
import threading
import time
from collections import deque
from typing import Any

import zmq

logger = logging.getLogger("atom")


def completion_payload(req_ids: Any, out: Any = None) -> bytes:
    """A completion as the head takes it (`recv_completion`)."""
    return pickle.dumps((tuple(req_ids), out))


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
        sends_completions: False where the last stage's runner sends them
            (`PPReporter`): this end then has no completion socket.
    """

    def __init__(
        self,
        pp_rank: int,
        pp_size: int,
        meta_addrs: list[str],
        token_addr: str,
        kv_status_addr: str = "",
        ctx: zmq.Context | None = None,
        sends_completions: bool = True,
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
        self._wake_fd: int | None = None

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
            # One wait for every head event: completions, KV status, `wake()`.
            self._wake_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
            self._head_poller = zmq.Poller()
            self._head_poller.register(self._token_recv, zmq.POLLIN)
            if self._kv_status_recv is not None:
                self._head_poller.register(self._kv_status_recv, zmq.POLLIN)
            self._head_poller.register(self._wake_fd, zmq.POLLIN)
        else:
            # Receive the scheduled batch from the head.
            self._meta_recv = self._ctx.socket(zmq.PULL)
            self._meta_recv.bind(meta_addrs[pp_rank])
            if self.is_last and sends_completions:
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

    def wait_head(self, timeout_ms: int) -> bool:
        """Head: block until a completion, a KV status report or a `wake()`
        arrives, at most `timeout_ms`; True if one did. Consumes only wakes."""
        ready = dict(self._head_poller.poll(timeout_ms))
        if self._wake_fd in ready:
            try:
                os.eventfd_read(self._wake_fd)
            except BlockingIOError:
                pass
        return bool(ready)

    def wake(self) -> None:
        """Head: end a `wait_head` now; from any thread."""
        fd = self._wake_fd
        if fd is not None:
            os.eventfd_write(fd, 1)

    def recv_kv_status(self, timeout_ms: int = 0) -> list[tuple[int, Any]]:
        """Head: drain all pending KV offload status messages.

        Returns a (possibly empty) list of ``(pp_rank, KVConnectorOutput)``
        tuples.  Non-blocking by default (``timeout_ms=0``).
        """
        if self._kv_status_recv is None:
            return []
        results: list[tuple[int, Any]] = []
        while self._kv_status_recv.poll(timeout_ms):
            pp_rank, output = pickle.loads(self._kv_status_recv.recv())
            results.append((pp_rank, output))
            timeout_ms = 0
        return results

    # ---- downstream / last side --------------------------------------------
    def recv_metadata(self, timeout_ms: int | None = None) -> Any:
        """Downstream: block for the head's scheduled batch."""
        if timeout_ms is not None and not self._meta_recv.poll(timeout_ms):
            return None
        return pickle.loads(self._meta_recv.recv())

    def send_kv_status(self, output: Any) -> None:
        """Downstream: send KV offload completion status to the head."""
        if self._kv_status_send is None:
            return
        self._kv_status_send.send(pickle.dumps((self.pp_rank, output)), copy=False)

    def send_completion(self, req_ids: Any, out: Any = None) -> None:
        """Last stage: report a finished batch, with its sampled output if any."""
        assert (
            self._token_send is not None
        ), "send_completion only valid on a last stage that sends completions"
        self._token_send.send(completion_payload(req_ids, out), copy=False)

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
        if self._wake_fd is not None:
            os.close(self._wake_fd)
            self._wake_fd = None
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
        """Queue `output` for the head without waiting; False if its pipe is full."""
        payload = pickle.dumps((self.pp_rank, output))
        with self._lock:
            try:
                self._sock.send(payload, zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return False
        return True

    def close(self) -> None:
        with self._lock:
            self._sock.close(linger=1000)


class PPKVStatusPush:
    """A one-rank stage's KV status pushed by its runner: deduplicated as the
    core's poll is, never dropped (a refused push goes out before the next)."""

    def __init__(self, pp_rank: int, kv_status_addr: str) -> None:
        from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator

        self._pusher = PPKVStatusPusher(pp_rank, kv_status_addr)
        self._unique = KVOutputAggregator(world_size=1)
        self._unsent: deque = deque()

    def push(self, output: Any) -> None:
        output = self._unique.aggregate([output])
        if not output.is_empty():
            self._unsent.append(output)
        self._flush()

    def _flush(self) -> None:
        while self._unsent and self._pusher.try_send(self._unsent[0]):
            self._unsent.popleft()

    def close(self, timeout: float = 2.0) -> None:
        """Send what the pipe refused (no later push would), `timeout` s at most,
        the head's exit drain (`KV_SHUTDOWN_DRAIN_TIMEOUT_S`): the socket's
        linger cannot deliver what is still here."""
        deadline = time.monotonic() + timeout
        self._flush()
        while self._unsent and time.monotonic() < deadline:
            time.sleep(0.01)
            self._flush()
        if self._unsent:
            logger.warning(
                "PP stage %d: %d KV status report(s) unsent at close",
                self._pusher.pp_rank,
                len(self._unsent),
            )
        self._pusher.close()
