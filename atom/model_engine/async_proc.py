# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""
Asynchronous I/O process management for model runner workers.

This module provides:

- :class:`AsyncIOProc`: A single worker process that runs a model runner
  and communicates via ZMQ sockets and shared-memory broadcast queues.
- :class:`AsyncIOProcManager`: Manages multiple ``AsyncIOProc`` workers,
  routes function calls via broadcast, and aggregates KV transfer outputs
  from all workers.
"""

import faulthandler
import logging
import multiprocessing
import os
import pickle
import queue
import signal
import threading
import time
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Thread
from typing import ClassVar

import zmq
import zmq.asyncio
from aiter.dist.shm_broadcast import MessageQueue

from atom.config import fly_ar_pull_default, local_device_index, quick_reduce_int4
from atom.kv_transfer.disaggregation import KVConnectorOutput, KVOutputAggregator
from atom.metrics.gc_pause import install_gc_pause_metrics
from atom.model_engine.block_table_codec import (
    FORWARD_RPC,
    BlockTableDeltaDecoder,
    BlockTableDeltaEncoder,
)
from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_METHODS,
    UTILITY_MANAGED_RUNNER_METHODS,
    RpcPayload,
    RpcResult,
    WeightReloadRefused,
    checked_timeout,
    is_plain_rpc_value,
)
from atom.model_engine.first_tokens import FirstTokens, FirstTokenSender
from atom.process_env import setup_model_runner_process
from atom.utils import (
    engine_process_name,
    envs,
    get_engine_inbound_addr,
    get_mp_context,
    get_open_zmq_ipc_path,
    init_exit_handler,
    make_zmq_socket,
    resolve_obj_by_qualname,
    set_process_title,
    shutdown_all_processes,
    worker_process_name,
)
from atom.utils.gc_utils import maybe_attach_gc_debug_callback, tune_gc
from atom.utils.host_wait import setup_worker_host_waits
from atom.utils.numa_utils import cap_worker_threads, numa_bind_to_node
from atom.utils.zmq_push import PushSender

logger = logging.getLogger("atom")

# What `AsyncIOProcManager.wake` queues among the forward's replies, and the
# RPCs whose wait it interrupts.
_WAKE = object()
_FORWARD_RPCS = frozenset({FORWARD_RPC, "dummy_execution"})


# A worker writes every thread's Python stack to its stderr (the server log) on
# this signal. The manager sends it once to each rank that leaves a KV
# aggregation unanswered past its timeout: a rank stuck there has stopped the
# whole pipeline, and the stack is the one thing the log cannot reconstruct.
STACK_DUMP_SIGNAL = signal.SIGUSR1


@dataclass
class _PendingKvAggregation:
    """Worker outputs retained for one outstanding KV aggregation RPC.

    Worker replies drain once and carry no generation identifier, so at most
    one aggregation may be outstanding. ``worker_outputs[rank]`` stays
    ``None`` until that rank's queue is consumed.
    """

    worker_outputs: list[KVConnectorOutput | None]
    started_at: float
    wait_warning_logged: bool = False

    def missing_worker_ranks(self) -> list[int]:
        return [
            rank for rank, output in enumerate(self.worker_outputs) if output is None
        ]


class AsyncIOProc:
    """A single worker process that runs a model runner with ZMQ I/O.

    Each worker receives function calls via shared-memory broadcast,
    executes them on the runner, and sends results back via ZMQ.
    KV aggregation outputs are sent on a dedicated channel to avoid
    mixing with regular forward outputs.

    Every output leaves from the main thread that computed it (`PushSender`),
    never through a sender thread: a handoff to one waits for the GIL the main
    thread holds, and rank 0's forward results were measured to arrive up to a
    switch interval (`sys.getswitchinterval()`, 5 ms) late that way; a send
    here has no handoff to wait for. One thread sends on each socket, so the
    sends take no lock -- none a signal handler running on that thread could
    be left waiting on.

    Args:
        label: Human-readable label for logging.
        output_addr: ZMQ endpoint of the primary output channel (rank 0's
            forward results), or ``None`` on every other rank. Calls arrive
            over the shared-memory broadcast queue, not a socket.
        input_shm_handle: Shared memory handle for the broadcast queue.
        runner_qualname: Fully qualified class name of the runner to instantiate.
        rank: TP rank of this worker.
        kv_output_addr: Optional ZMQ endpoint for KV aggregation output.
        rpc_output_addr: ZMQ endpoint for generic collective-RPC
            replies. Every rank owns one, unlike the primary channel which
            only rank 0 has, so the caller can prove all ranks answered.
        is_remote: This rank runs on another node than the engine
            (tp_multinode.py) and reads the broadcast queue over TCP.
        side_kv_addr: Optional ZMQ endpoint for KV connector metadata the
            engine sends beside the RPC stream (`recv_side_kv`).
    """

    # Function names whose output goes to the KV channel instead of primary
    _KV_FUNC_NAMES = frozenset(["async_proc_aggregation"])
    # With a side channel: a lock that keeps its `process_kvconnector_output`
    # apart from the RPC loop's, and the failure the RPC loop raises for it.
    _kv_meta_lock = nullcontext()
    _side_kv_error: BaseException | None = None
    # ATOM_DSPARK_PD_REPLY_AT_LAUNCH: sends the ids of a pass that replied when
    # it was launched (`_bind_first_token_sink`).
    _first_tokens: FirstTokenSender | None = None

    def __init__(
        self,
        label: str,
        output_addr: str | None,
        input_shm_handle: int,
        runner_qualname: str,
        rank: int,
        kv_output_addr: str | None = None,
        all_ranks_barrier=None,
        *args,
        rpc_output_addr: str,
        is_remote: bool = False,
        side_kv_addr: str | None = None,
        **kwargs,
    ):
        # Bind this worker's lifetime to its parent EngineCore: if the parent
        # exits for any reason, have the kernel reap this process immediately
        # instead of leaving it orphaned. A ModelRunner worker holds a large GPU
        # allocation and the custom all-reduce IPC resources; an orphan blocks
        # forever in busy_loop() on the shm dequeue while keeping those pinned,
        # causing the stale-IPC all-reduce crash on the next restart. Must be
        # armed here, before any GPU / IPC state is created.
        from atom.utils import enable_orphan_reaping

        enable_orphan_reaping()
        # Before any RPC can stall: the manager may send this from then on, and
        # the default action of SIGUSR1 would end the process.
        faulthandler.register(STACK_DUMP_SIGNAL, all_threads=True)

        # Named once, before anything logs: `ps`, the GC lines here and the
        # freeze line the runner emits over RPC all have to be the same string,
        # or a dp deployment's workers are indistinguishable from each other.
        name = worker_process_name(args[0] if args else None, rank)
        set_process_title(name)

        # Second-order next to the EngineCore's call but not zero: without it
        # a freeze still lands at the wave boundary, where the prefill burst
        # churns enough objects to trigger gen-2 here. Runs before the model
        # is built so the thresholds cover the startup heap. Freezing that heap
        # happens later, via the EngineCore's `freeze_gc_heap` RPC.
        tune_gc()
        maybe_attach_gc_debug_callback(name)
        install_gc_pause_metrics(f"{engine_process_name(args[0])}/{name}")

        # NUMA-local CPU/memory pinning (see atom.utils.numa_utils): the node
        # of the GPU ModelRunner picks (`local_device_index`), gated by
        # ATOM_NUMA_BIND. Before any large allocation, so first-touch lands
        # memory locally. A failure warns and leaves the worker unbound
        # (numa_bind_to_node's own handling).
        numa_bind_to_node(local_device_index(args[0], rank), label)
        config = args[0]
        # Before the worker's first ATen call (cap_worker_threads' docstring).
        cap_worker_threads(config)
        # Before the runner's first GPU queue: under ATOM_HIP_BLOCKING_SYNC its
        # waits then sleep. Reads the host-wait knobs once, so a malformed one
        # fails here rather than at a serving worker's first wait.
        setup_worker_host_waits()
        self.label = f"AsyncIOProc({label})"
        self.rank = rank

        self.rpc_broadcast_mq = MessageQueue.create_from_handle(input_shm_handle, rank)
        if is_remote:
            from atom.model_engine.tp_multinode import await_release

            await_release(self.rpc_broadcast_mq)
        import atexit

        atexit.register(self._cleanup_shared_memory)
        init_exit_handler(self)

        # Rank 0's forward results; every rank's KV completion answers; every
        # rank's generic collective-RPC replies, so a caller can tell "all
        # ranks finished" from "rank 0 finished".
        self.primary_output = (
            PushSender(output_addr) if output_addr is not None else None
        )
        self.kv_output = (
            PushSender(kv_output_addr) if kv_output_addr is not None else None
        )
        self.rpc_output = PushSender(rpc_output_addr)

        self.all_ranks_barrier = all_ranks_barrier
        self._block_table_decoder = BlockTableDeltaDecoder()

        setup_model_runner_process(
            master_addr=config.master_addr,
            master_port=str(config.port),
            quick_reduce_int4=quick_reduce_int4(config),
            gluon_fused_ar=envs.ATOM_ENABLE_GLUON_FUSED_AR,
            mono_poll_sleep_units=config.mono_poll_sleep_units,
            fly_ar_pull=fly_ar_pull_default(config),
        )
        runner_class = resolve_obj_by_qualname(runner_qualname)
        self.runners: list[object] = []
        self.runners = [runner_class(rank, *args, **kwargs)]
        if side_kv_addr is not None:
            self._kv_meta_lock = threading.Lock()
            threading.Thread(
                target=self.recv_side_kv, args=(side_kv_addr,), daemon=True
            ).start()
        self._bind_early_output_sink()
        if output_addr is not None and envs.ATOM_DSPARK_PD_REPLY_AT_LAUNCH:
            self._bind_first_token_sink(output_addr)
        self.busy_loop()

    def _bind_early_output_sink(self) -> None:
        """Early output (`ATOM_DSPARK_EARLY_OUTPUT`): give the runner of the
        rank that answers (the one with the primary channel) a way to send a
        forward's output before the forward returns.

        The primary channel's own sender: the forward runs on this (main)
        thread, the one every other send on it comes from, so there is no
        second socket or thread to order against. At most one forward is
        outstanding, and its early-sent output is the only reply the manager
        gets for it (the forward then returns None, which `busy_loop` does not
        send)."""
        if self.primary_output is None or not envs.ATOM_DSPARK_EARLY_OUTPUT:
            return
        for runner in self.runners:
            if hasattr(runner, "early_output_sink"):
                runner.early_output_sink = self.primary_output.send

    def _bind_first_token_sink(self, output_addr: str) -> None:
        """`ATOM_DSPARK_PD_REPLY_AT_LAUNCH`: give the runner a sender for the
        sampled ids of a pass whose reply has gone ahead of them. A socket of
        its own to the primary channel, since they leave from another thread
        too; the manager takes them by their type (`FirstTokens`), so nothing
        depends on which of the two sockets it reads first."""
        self._first_tokens = FirstTokenSender(PushSender(output_addr).send)
        for runner in self.runners:
            runner.first_token_sink = self._first_tokens

    def exit(self):
        if not getattr(self, "still_running", True):
            return
        self.still_running = False
        if self._first_tokens is not None:
            self._first_tokens.stop()
        logger.debug(f"{self.label}: Shutting down runner...")
        for el in self.runners:
            el.exit()
        # Close shared memory reader handle to prevent resource_tracker leak
        self._cleanup_shared_memory()
        # The senders stay open: the process ends right after, and `exit` may
        # run in the SIGTERM handler on the main thread, in the middle of a
        # send on one of them -- a close here would close a socket the
        # interrupted frame is using. Nothing lingers on them (`PushSender`).

    def _cleanup_shared_memory(self):
        """Close shared memory handles owned by this process."""
        if hasattr(self, "rpc_broadcast_mq"):
            mq = self.rpc_broadcast_mq
            if hasattr(mq, "buffer") and hasattr(mq.buffer, "shared_memory"):
                try:
                    mq.buffer.shared_memory.close()
                except Exception as e:  # noqa: BLE001 - teardown must not raise
                    # Already-closed handles and a racing peer's unlink both
                    # land here; neither is actionable during shutdown, but a
                    # silent pass hides genuine leaks from anyone debugging one.
                    logger.debug(f"{self.label}: shm close failed: {e}")

    def recv_side_kv(self, addr: str) -> None:
        """Run, on this thread, the KV connector metadata the engine sends
        beside the RPC stream: loads it starts while this worker is inside a
        forward. Submitting a load only queues copy jobs. A failure ends the
        channel and is raised by the RPC loop at its next call."""
        with (
            zmq.Context() as ctx,
            make_zmq_socket(ctx, addr, zmq.PULL, bind=False, linger=0) as socket,
        ):
            while getattr(self, "still_running", True):
                if not socket.poll(timeout=1000):
                    continue
                meta = pickle.loads(socket.recv())
                try:
                    with self._kv_meta_lock:
                        for runner in self.runners:
                            runner.process_kvconnector_output(meta)
                except BaseException as exc:  # noqa: BLE001 - raised by busy_loop
                    self._side_kv_error = exc
                    return

    @staticmethod
    def _serialize_rpc_result(result: RpcResult) -> list[bytes]:
        """Serialize once, request id apart so a corrupt body stays
        attributable; an unpicklable value becomes a picklable failure on the
        same channel."""
        try:
            body = pickle.dumps(result)
        except Exception as exc:  # noqa: BLE001 - report over the same channel
            body = pickle.dumps(
                RpcResult(
                    result.request_id,
                    result.tp_rank,
                    error=f"unpicklable RPC result: {type(exc).__name__}: {exc}",
                )
            )
        return [result.request_id.encode("utf-8"), body]

    def busy_loop(self):
        """Main event loop: dequeue RPCs and dispatch to runners."""
        while True:
            func_name, args = self.get_func()
            if self._side_kv_error is not None:
                raise RuntimeError(
                    f"{self.label}: KV connector metadata sent beside a forward failed"
                ) from self._side_kv_error
            if self._first_tokens is not None and self._first_tokens.error is not None:
                raise RuntimeError(
                    f"{self.label}: a pass's sampled ids could not be sent"
                ) from self._first_tokens.error
            payload = (
                args[0] if len(args) == 1 and isinstance(args[0], RpcPayload) else None
            )
            if payload is None:
                call_args, call_kwargs = args, {}
                need_barrier = False
            else:
                call_args = payload.args
                call_kwargs = payload.call_kwargs()
                need_barrier = payload.barrier

            for runner in self.runners:
                if payload is not None:
                    out = self._run_generic_rpc(
                        runner, func_name, call_args, call_kwargs, payload
                    )
                else:
                    func = getattr(runner, func_name, None)
                    if func is None:
                        continue
                    if func_name == "process_kvconnector_output":
                        with self._kv_meta_lock:
                            out = func(*call_args)
                    else:
                        out = func(*call_args)
                if need_barrier and self.all_ranks_barrier is not None:
                    try:
                        self.all_ranks_barrier.wait()
                    except threading.BrokenBarrierError:
                        if payload is None:
                            raise
                        # Broken by the manager once a rank is found dead: that
                        # rank can never arrive, and this one would otherwise
                        # wait for it forever instead of answering.
                        out = self._failure(
                            payload,
                            f"{func_name!r} ran, but the barrier broke "
                            f"before every TP rank reached it",
                        )
                if payload is not None:
                    # Generic replies go to this rank's own channel. Routing
                    # them to the primary would drop every rank but 0, which is
                    # the whole limitation the channel exists to remove.
                    self.rpc_output.send_multipart(self._serialize_rpc_result(out))
                elif out is not None:
                    if (
                        self.primary_output is not None
                        and func_name not in self._KV_FUNC_NAMES
                    ):
                        self.primary_output.send(out)
                    if self.kv_output is not None and func_name in self._KV_FUNC_NAMES:
                        self.kv_output.send(out)
            if func_name == "exit":
                break
        logger.debug(f"{self.label}: exit busy_loop...")

    def _run_generic_rpc(
        self,
        runner: object,
        func_name: str,
        call_args: tuple,
        call_kwargs: dict,
        payload: RpcPayload,
    ) -> RpcResult:
        """Invoke one generic RPC, converting every outcome into a reply.

        Never raises and never returns ``None``: a missing or malformed method
        name, a raising target and a return that is not plain data become an
        ``RpcResult`` carrying ``error``; `_serialize_rpc_result` still
        converts an unpicklable value before it writes the socket. Anything else would
        leave the caller blocked in an untimed queue get, which is how a typo
        in a method name currently costs five minutes and reports a timeout
        instead of the typo.
        """
        try:
            func = getattr(runner, func_name, None)
        except Exception as exc:  # noqa: BLE001 - reported to the caller instead
            # getattr's default covers AttributeError only. A non-string name
            # raises TypeError, which would otherwise end this worker's loop.
            return self._failure(
                payload,
                f"cannot look up {func_name!r} on {type(runner).__name__}: "
                f"{type(exc).__name__}: {exc}",
            )
        if func is None:
            return self._failure(
                payload, f"{type(runner).__name__} has no method {func_name!r}"
            )
        try:
            value = func(*call_args, **call_kwargs)
        except Exception as exc:  # noqa: BLE001 - reported to the caller instead
            return self._failure(
                payload,
                f"{type(exc).__name__}: {exc}",
                refused_before_writing=isinstance(exc, WeightReloadRefused),
            )
        if not is_plain_rpc_value(value):
            return self._failure(
                payload,
                f"{func_name!r} returned a {type(value).__name__} that is not "
                f"plain data: an RPC reply may hold only None, bool, int, "
                f"float, str and bytes, in lists, tuples and dicts",
            )
        return RpcResult(payload.request_id, self.rank, value=value)

    def _failure(
        self, payload: RpcPayload, error: str, *, refused_before_writing: bool = False
    ) -> RpcResult:
        """This rank's reply to *payload* when the call could not succeed."""
        return RpcResult(
            payload.request_id,
            self.rank,
            error=error,
            refused_before_writing=refused_before_writing,
        )

    def get_func(self):
        method_name, *args = self.rpc_broadcast_mq.dequeue()
        return method_name, self._block_table_decoder.decode_rpc(method_name, args)


def _alive(proc) -> bool:
    """``is_alive()``, except that a process teardown has closed is not."""
    try:
        return proc.is_alive()
    except ValueError:  # closed by shutdown_all_processes
        return False


@dataclass(frozen=True)
class _RpcReceiveError:
    request_id: str
    error: str


class AsyncIOProcManager:
    """Manages a pool of :class:`AsyncIOProc` workers.

    Handles process lifecycle, function dispatch via shared-memory broadcast,
    and KV output aggregation across all workers.

    The manager maintains two output channels:
    - **Primary channel** (rank 0 only): Regular forward outputs.
    - **KV channels** (all ranks): Per-worker KV transfer status, aggregated
      by :class:`KVOutputAggregator` before returning to the caller.

    Args:
        finalizer: Callback invoked when the manager shuts down.
        proc_num: Number of worker processes (= TP world size).
        runner: Fully qualified class name of the model runner.
        *args: Additional arguments forwarded to the runner constructor.
    """

    # ATOM_DSPARK_PD_REPLY_AT_LAUNCH: the engine's `HeldFirstTokens`, given the
    # ids that follow a reply on the thread that receives them.
    first_tokens = None
    # The TP ranks on other nodes (tp_multinode.RemoteRanks), if any.
    remote_ranks = None
    # One PUSH socket per worker's side channel (`send_side_kv`), if any.
    side_kv_sockets: tuple = ()
    # Called on the calling thread by a `call_func` that waits for a forward,
    # each time `wake` is called meanwhile.
    while_forward = None
    _wake_queued = False
    # Called on the calling thread by a `call_func` that waits for a forward,
    # once, right after the forward was sent.
    forward_sent = None

    # The public collective_rpc runs only these.
    _PUBLIC_RPC_METHODS: ClassVar[frozenset[str]] = COLLECTIVE_RPC_METHODS
    # Names the engine's wire protocol owns, which even the utility handler's
    # transport may not send. With the utility-managed ones, which need
    # EngineUtilityHandler to keep engine state around their worker call,
    # they are what must never be opened to the public path.
    _PROTOCOL_RPC_NAMES: ClassVar[frozenset[str]] = frozenset(
        {FORWARD_RPC, "exit", *AsyncIOProc._KV_FUNC_NAMES}
    )
    _RESERVED_RPC_NAMES: ClassVar[frozenset[str]] = frozenset(
        {*_PROTOCOL_RPC_NAMES, *UTILITY_MANAGED_RUNNER_METHODS}
    )

    def __init__(
        self,
        finalizer,
        proc_num: int,
        runner: str,
        *args,
        local_proc_num: int | None = None,
        on_worker_failure=None,
        kv_progress_event: threading.Event | None = None,
    ):
        self.parent_finalizer = finalizer
        self.on_worker_failure = on_worker_failure
        self.kv_progress_event = kv_progress_event
        self.proc_num = proc_num
        # Ranks from local_proc_num on run on other nodes (tp_multinode.py) and
        # reach this node over TCP.
        self.local_proc_num = proc_num if local_proc_num is None else local_proc_num
        n_remote = proc_num - self.local_proc_num
        host = args[0].parallel_config.data_parallel_master_ip if n_remote else None

        output_addr = get_open_zmq_ipc_path()
        self.procs: list[multiprocessing.Process] = []
        ctx = get_mp_context()
        self.runner_label = runner.split(".")[-1]
        self.label = f"AsyncIOProcManager({self.runner_label})"

        self.rpc_broadcast_mq = MessageQueue(
            proc_num,
            self.local_proc_num,
            max_chunk_bytes=16 * 1024 * 1024,
            connect_ip=host,
        )
        self._block_table_encoder = BlockTableDeltaEncoder()
        scheduler_output_handle = self.rpc_broadcast_mq.export_handle()
        self.still_running = True
        # Register atexit to clean up shared memory even if exit() doesn't complete
        import atexit

        atexit.register(self._cleanup_shared_memory)
        # A multiprocessing barrier cannot reach another node; barrier RPCs are
        # refused instead (see _collective_rpc).
        self.all_ranks_barrier = None if n_remote else ctx.Barrier(proc_num)
        init_exit_handler(self)

        # KV output aggregation infrastructure
        self.kv_output_aggregator: KVOutputAggregator | None = None
        self.kv_output_addrs = [self._reply_addr(i, host) for i in range(proc_num)]
        self.kv_outputs_queues: list[queue.Queue] = [
            queue.Queue() for _ in range(proc_num)
        ]
        self._pending_kv_aggregation: _PendingKvAggregation | None = None
        self._kv_agg_stall_s = envs.ATOM_KV_AGG_STALL_S
        self.kv_output_threads: list[threading.Thread] = []

        # Generic collective-RPC reply channels, one per rank
        self.rpc_output_addrs = [self._reply_addr(i, host) for i in range(proc_num)]
        self.rpc_outputs_queues: list[queue.Queue] = [
            queue.Queue() for _ in range(proc_num)
        ]
        self.rpc_output_threads: list[threading.Thread] = []
        # Every call reads these same per-rank queues; see collective_rpc.
        self._rpc_lock = threading.Lock()
        # rank -> exit code, written by the monitor before it tears down.
        self._dead_ranks: dict[int, int | None] = {}
        # A channel each worker reads while it runs a forward. Local workers
        # only: a remote rank takes every call through the broadcast queue.
        side_kv_addrs = [None] * self.local_proc_num
        if envs.ATOM_OFFLOAD_MIDFORWARD_LOAD and not n_remote:
            side_kv_addrs = [get_open_zmq_ipc_path() for _ in side_kv_addrs]

        for i in range(self.local_proc_num):
            label = f"ModelRunner{i}/{proc_num}"
            process = ctx.Process(
                target=AsyncIOProc,
                name=label,
                args=(
                    label,
                    # Only rank 0 gets the primary output address
                    output_addr if i == 0 else None,
                    scheduler_output_handle,
                    runner,
                    i,
                    self.kv_output_addrs[i],
                    self.all_ranks_barrier,
                    *args,
                ),
                # Keyword-only on AsyncIOProc, so it cannot be mistaken for one
                # of the *args forwarded to the runner's constructor.
                kwargs={
                    "rpc_output_addr": self.rpc_output_addrs[i],
                    "side_kv_addr": side_kv_addrs[i],
                },
            )
            process.start()
            self.procs.append(process)

        self.zmq_ctx = zmq.Context(io_threads=2)
        self.side_kv_sockets = tuple(
            make_zmq_socket(self.zmq_ctx, addr, zmq.PUSH, bind=True, linger=0)
            for addr in side_kv_addrs
            if addr is not None
        )
        for sock in self.side_kv_sockets:
            # Every worker connects at startup: one that does not take a send
            # is broken, and `zmq.Again` then fails the engine instead of
            # hanging it.
            sock.setsockopt(zmq.SNDTIMEO, 2000)

        # Primary output queue (rank 0 only)
        self.outputs_queue: queue.Queue = queue.Queue()
        self.output_thread = threading.Thread(
            target=self.process_output_sockets,
            name=f"{self.label}_output_thread",
            args=(output_addr,),
            daemon=True,
        )
        self.output_thread.start()

        # Per-worker KV output channels
        for i, output_addr in enumerate(self.kv_output_addrs):
            t = threading.Thread(
                target=self.process_kv_output_sockets,
                name=f"{self.label}_kv_output_thread_{i}",
                args=(output_addr, i),
                daemon=True,
            )
            t.start()
            self.kv_output_threads.append(t)

        # Per-worker collective-RPC reply channels
        for i, output_addr in enumerate(self.rpc_output_addrs):
            t = threading.Thread(
                target=self.process_rpc_output_sockets,
                name=f"{self.label}_rpc_output_thread_{i}",
                args=(output_addr, i),
                daemon=True,
            )
            t.start()
            self.rpc_output_threads.append(t)

        if n_remote:
            from atom.model_engine.tp_multinode import (
                RemoteRanks,
                release_remote_readers,
            )

            self.remote_ranks = RemoteRanks(
                args[0],
                {
                    "proc_num": proc_num,
                    "local_proc_num": self.local_proc_num,
                    "handle": scheduler_output_handle,
                    "runner": runner,
                    "args": args,
                    "kv_output_addrs": self.kv_output_addrs,
                    "rpc_output_addrs": self.rpc_output_addrs,
                },
            )
        self.monitor_procs()
        if n_remote:
            release_remote_readers(
                self.rpc_broadcast_mq, n_remote, lambda: self.still_running
            )

    def _reply_addr(self, rank: int, host: str | None) -> str:
        """Where `rank` sends its replies: IPC from this node, TCP from another."""
        return get_engine_inbound_addr(None if rank < self.local_proc_num else host)

    def exit(self):
        if not self.still_running:
            return
        self.still_running = False
        self._cleanup_shared_memory()
        logger.info(f"{self.label}: shutdown all runners...")
        deadline = time.monotonic() + envs.ATOM_SHUTDOWN_TIMEOUT_S
        for proc in self.procs:
            if proc.is_alive():
                proc.join(timeout=max(deadline - time.monotonic(), 0))
        shutdown_all_processes(self.procs, allowed_seconds=1)
        self.procs = []
        if self.remote_ranks is not None:
            self.remote_ranks.close()
        self.output_thread.join(timeout=1)
        for thread in self.kv_output_threads:
            thread.join(timeout=0.5)
        for thread in self.rpc_output_threads:
            thread.join(timeout=0.5)
        logger.info(f"{self.label}: All runners are shutdown.")
        for sock in self.side_kv_sockets:
            sock.close(linger=0)
        self.outputs_queue.put_nowait(SystemExit())

        self.parent_finalizer()

    def _cleanup_shared_memory(self):
        """Clean up shared memory (creator side: close + unlink)."""
        if hasattr(self, "rpc_broadcast_mq"):
            mq = self.rpc_broadcast_mq
            if hasattr(mq, "buffer") and hasattr(mq.buffer, "shared_memory"):
                try:
                    shm = mq.buffer.shared_memory
                    if mq.buffer.is_creator:
                        shm.unlink()
                        mq.buffer.is_creator = False
                    shm.close()
                except Exception as e:  # noqa: BLE001 - teardown must not raise
                    # Creator side: an unlink of an already-removed segment is
                    # the common case and is harmless. Log rather than pass so
                    # a real leak is visible to whoever goes looking.
                    logger.debug(f"{self.label}: shm unlink/close failed: {e}")

    def process_output_sockets(self, output_address: str):
        """Receive results from rank 0's primary output channel."""
        output_socket = make_zmq_socket(self.zmq_ctx, output_address, zmq.PULL)
        try:
            poller = zmq.Poller()
            poller.register(output_socket, zmq.POLLIN)
            while self.still_running:
                socks = poller.poll(timeout=1000)
                if not socks:
                    continue
                obj = output_socket.recv(copy=False)
                obj = pickle.loads(obj)
                if isinstance(obj, FirstTokens):
                    self._first_tokens_arrived(obj)
                    continue
                self.outputs_queue.put_nowait(obj)
        finally:
            output_socket.close(linger=0)
            logger.debug(f"{self.label}: output thread exit")

    def _first_tokens_arrived(self, tokens: FirstTokens) -> None:
        try:
            self.first_tokens.arrived(tokens)
        except Exception as exc:
            # Its requests would never be answered: end the engine, whose
            # thread waits on this queue, as a worker's death does.
            logger.exception(f"{self.label}: first tokens could not be handed out")
            self.outputs_queue.put_nowait(SystemExit(f"first tokens: {exc}"))

    def process_kv_output_sockets(self, output_address: str, worker_id: int):
        """Receive KV output from each worker's dedicated channel."""
        output_socket = make_zmq_socket(self.zmq_ctx, output_address, zmq.PULL)
        try:
            poller = zmq.Poller()
            poller.register(output_socket, zmq.POLLIN)
            while self.still_running:
                socks = poller.poll(timeout=1000)
                if not socks:
                    continue
                obj = output_socket.recv(copy=False)
                obj = pickle.loads(obj)
                self.kv_outputs_queues[worker_id].put_nowait(obj)
                if self.kv_progress_event is not None:
                    self.kv_progress_event.set()
        finally:
            output_socket.close(linger=0)
            logger.debug(f"{self.label}: kv output thread {worker_id} exit")

    def process_rpc_output_sockets(self, output_address: str, worker_id: int):
        """Receive generic collective-RPC replies from one worker."""
        output_socket = make_zmq_socket(self.zmq_ctx, output_address, zmq.PULL)
        try:
            poller = zmq.Poller()
            poller.register(output_socket, zmq.POLLIN)
            while self.still_running:
                socks = poller.poll(timeout=1000)
                if not socks:
                    continue
                request_id_frame, body = output_socket.recv_multipart(copy=False)
                request_id = bytes(request_id_frame).decode("utf-8", errors="replace")
                try:
                    obj = pickle.loads(body)
                except Exception as exc:
                    obj = _RpcReceiveError(
                        request_id,
                        f"could not decode RPC reply from TP rank {worker_id}: "
                        f"{type(exc).__name__}: {exc}",
                    )
                    logger.exception(obj.error)
                self.rpc_outputs_queues[worker_id].put_nowait(obj)
        finally:
            output_socket.close(linger=0)
            logger.debug(f"{self.label}: rpc output thread {worker_id} exit")

    def collective_rpc(
        self,
        func_name: str,
        payload: RpcPayload,
        timeout: float = 300.0,
    ) -> list[RpcResult]:
        """Public worker RPC: runs only the methods in COLLECTIVE_RPC_METHODS."""
        return self._collective_rpc(
            func_name, payload, timeout, allow_utility_managed=False
        )

    def utility_rpc(
        self,
        func_name: str,
        payload: RpcPayload,
        timeout: float = 300.0,
    ) -> list[RpcResult]:
        """All-rank transport for EngineUtilityHandler-owned methods."""
        return self._collective_rpc(
            func_name, payload, timeout, allow_utility_managed=True
        )

    def _collective_rpc(
        self,
        func_name: str,
        payload: RpcPayload,
        timeout: float,
        *,
        allow_utility_managed: bool,
    ) -> list[RpcResult]:
        """Run *func_name* on every TP runner and return one reply per rank.

        Unlike :meth:`call_func`, which surfaces only rank 0's return, this
        collects from every rank's own channel, so "all ranks finished" is
        observable.

        Calls are serialized. Every caller reads the same per-rank channels, so
        two outstanding at once would each take the other's replies, drop them
        as stale, and time out. What the ``request_id`` buys here is that a late
        reply from a call that already gave up is recognised and dropped,
        rather than taken as the next call's answer.

        Always returns ``proc_num`` results in rank order. A rank that died, or
        that did not answer within *timeout*, yields a failed ``RpcResult``
        rather than an exception or a short list -- the caller needs to know
        *which* rank is missing, and a raise here would lose the ranks that did
        answer.
        """
        if not isinstance(payload, RpcPayload):
            raise TypeError(
                f"collective_rpc needs an RpcPayload, got {type(payload).__name__}"
            )
        # Reached from the utility handler too, with whatever timeout the
        # utility command carried.
        timeout = checked_timeout(timeout)
        if not allow_utility_managed:
            if func_name not in self._PUBLIC_RPC_METHODS:
                raise ValueError(
                    f"{self.label}: {func_name!r} is not open to collective_rpc, "
                    f"which runs only {sorted(self._PUBLIC_RPC_METHODS)}"
                )
        elif func_name in self._PROTOCOL_RPC_NAMES:
            # Each would break the protocol this path goes around. The workers'
            # decoder resets its cached rows on a forward the encoder never saw,
            # failing the next scheduled one. Exit tears down every worker's
            # runner and ends its loop, behind a reply that reads as success.
            # And a KV aggregation drains transfer completions the scheduler
            # would then never see, stalling the requests waiting on them.
            raise ValueError(
                f"{self.label}: {func_name!r} is reserved for the engine's own "
                f"protocol and cannot go through collective_rpc"
            )

        if timeout <= 0:
            # Sent anyway, every rank ran it while this call gave up at once and
            # dropped their replies as late: a failure reported for work that
            # happened -- a resume that took effect while the engine still
            # recorded the weights offloaded -- which a retry then repeated.
            error = (
                f"the deadline for {func_name!r} had passed before it was sent, "
                f"so no TP rank ran it"
            )
            return [
                RpcResult(
                    payload.request_id, rank, error=error, refused_before_writing=True
                )
                for rank in range(self.proc_num)
            ]

        if payload.barrier and self.local_proc_num < self.proc_num:
            error = (
                f"cannot run barrier RPC {func_name!r}: the TP ranks on other "
                f"nodes share no barrier with this one"
            )
            return [
                RpcResult(payload.request_id, rank, error=error)
                for rank in range(self.proc_num)
            ]

        logger.debug(
            f"{self.label}: collective_rpc {func_name} id={payload.request_id}"
        )
        with self._rpc_lock:
            barrier = getattr(self, "all_ranks_barrier", None)
            if payload.barrier and barrier is not None and barrier.broken:
                error = (
                    f"cannot run barrier RPC {func_name!r}: the TP barrier is "
                    f"broken; restart the runner manager"
                )
                return [
                    RpcResult(
                        payload.request_id,
                        rank,
                        error=error,
                        refused_before_writing=True,
                    )
                    for rank in range(self.proc_num)
                ]
            self.rpc_broadcast_mq.enqueue((func_name, payload))

            # This call's own copy: a worker's death makes the monitor run
            # exit(), which empties self.procs while replies are still awaited.
            procs = list(self.procs)
            deadline = time.monotonic() + timeout
            results: list[RpcResult] = []
            for rank, output_queue in enumerate(self.rpc_outputs_queues):
                results.append(
                    self._await_rank_reply(
                        rank, output_queue, func_name, payload, deadline, procs
                    )
                )
        return results

    def _await_rank_reply(
        self,
        rank: int,
        output_queue: queue.Queue,
        func_name: str,
        payload: RpcPayload,
        deadline: float,
        procs: list,
    ) -> RpcResult:
        """Wait for one rank's reply, or synthesise the reason there is none."""
        while True:
            remaining = deadline - time.monotonic()
            try:
                # Poll rather than block for the whole budget, so a worker that
                # dies mid-call is reported promptly instead of at the deadline.
                reply = output_queue.get(timeout=max(0.0, min(1.0, remaining)))
            except queue.Empty:
                # Before this call can give up: once it has, nothing else would
                # release ranks still waiting on a dead one.
                self._break_barrier_for_dead_ranks(procs)
                # Death before the deadline, even once it has passed: waiting on
                # another rank can use up the budget, and a rank that died is
                # still the reason this one never answered.
                dead = dict(self._dead_ranks)
                if rank in dead:
                    error = (
                        f"TP rank {rank} died before answering {func_name!r} "
                        f"(exitcode={dead[rank]})"
                    )
                elif not self.still_running:
                    # Teardown stops every rank and their reply threads with
                    # them, so no answer can come any more.
                    cause = f", after TP rank(s) {sorted(dead)} died" if dead else ""
                    error = (
                        f"TP rank {rank} was shut down before answering "
                        f"{func_name!r}{cause}"
                    )
                elif rank < len(procs) and not _alive(procs[rank]):
                    error = f"TP rank {rank} died before answering {func_name!r}"
                elif remaining <= 0:
                    error = f"timed out waiting for {func_name!r} on TP rank {rank}"
                else:
                    continue
            else:
                if isinstance(reply, _RpcReceiveError):
                    if reply.request_id != payload.request_id:
                        logger.warning(
                            "%s: dropping stale unreadable reply %s from rank %d "
                            "while awaiting %s",
                            self.label,
                            reply.request_id,
                            rank,
                            payload.request_id,
                        )
                        continue
                    error = reply.error
                elif not isinstance(reply, RpcResult):
                    error = (
                        f"unexpected reply type {type(reply).__name__} from rank {rank}"
                    )
                elif reply.request_id != payload.request_id:
                    # A late reply from an earlier call. Dropping it is correct:
                    # that caller has already been answered or has given up.
                    logger.warning(
                        "%s: dropping stale reply %s from rank %d while awaiting %s",
                        self.label,
                        reply.request_id,
                        rank,
                        payload.request_id,
                    )
                    continue
                elif reply.tp_rank != rank:
                    error = (
                        f"reply rank mismatch: channel {rank} carried {reply.tp_rank}"
                    )
                else:
                    return reply
            return RpcResult(payload.request_id, rank, error=error)

    def _break_barrier_for_dead_ranks(self, procs: list) -> None:
        """Release the ranks waiting at the barrier once one can never arrive.

        A dead rank never reaches it, so the rest would wait there forever and
        never answer. Breaking it hands each of them a BrokenBarrierError to
        answer with instead. A rank that is only slow is left to the deadline:
        it can still arrive, and a broken barrier stays broken for every later
        call that needs one.

        Checked while waiting on any call, not only barrier ones: a barrier
        call that timed out on a slow rank leaves the rest waiting, and if that
        rank dies afterwards, only a later call is there to notice. Not during
        teardown, which stops every rank anyway.
        """
        barrier = getattr(self, "all_ranks_barrier", None)
        if barrier is None or barrier.broken or not self.still_running:
            return
        dead = [rank for rank, proc in enumerate(procs) if not _alive(proc)]
        if dead:
            logger.error(
                "%s: TP rank(s) %s died during a barrier call; releasing the rest",
                self.label,
                dead,
            )
            barrier.abort()

    def call_func(self, func_name: str, *args, wait_out: bool = False):
        """Standard RPC call for non-KV operations."""
        logger.debug(f"{self.label}: call_func {func_name} {args}")
        args = self._block_table_encoder.encode_rpc(func_name, args)
        msg = (func_name, *args)
        self.rpc_broadcast_mq.enqueue(msg)
        if wait_out:
            if self.forward_sent is not None and func_name in _FORWARD_RPCS:
                self.forward_sent()
            ret = self.outputs_queue.get()
            while ret is _WAKE:
                self._wake_queued = False
                if func_name in _FORWARD_RPCS and self.while_forward is not None:
                    self.while_forward()
                ret = self.outputs_queue.get()
            if isinstance(ret, SystemExit):
                raise ret
            return ret

    def wake(self) -> None:
        """Any thread: have the `call_func` that waits for a forward call
        `while_forward` once more. With no forward awaited, the next call that
        waits takes it: a forward runs it first, any other drops it."""
        if self.while_forward is not None and not self._wake_queued:
            self._wake_queued = True
            self.outputs_queue.put_nowait(_WAKE)

    def run_beside_forward(self, until: float, over) -> None:
        """Engine thread, with no call outstanding while the device still runs
        the last forward: until `time.monotonic()` reaches ``until``, or
        ``over()``, call `while_forward` each time `wake` is called."""
        while not over() and (left := until - time.monotonic()) > 0:
            try:
                out = self.outputs_queue.get(timeout=min(left, 0.005))
            except queue.Empty:
                continue
            if isinstance(out, SystemExit):
                raise out
            if out is not _WAKE:
                raise RuntimeError(f"{self.label}: a reply nothing waits for: {out!r}")
            self._wake_queued = False
            self.while_forward()

    def reply_arrived(self) -> bool:
        """Whether the reply a `call_func` waits for is already queued (a
        queued wake is none)."""
        with self.outputs_queue.mutex:
            return any(out is not _WAKE for out in self.outputs_queue.queue)

    def send_side_kv(self, meta) -> None:
        """Hand KV connector metadata to every worker's side channel, which a
        worker reads while it runs a forward (`AsyncIOProc.recv_side_kv`)."""
        payload = pickle.dumps(meta)
        for sock in self.side_kv_sockets:
            sock.send(payload)

    def _start_kv_aggregation(
        self, func_name: str, args: tuple[object, ...]
    ) -> _PendingKvAggregation:
        """Broadcast one KV aggregation RPC and record its empty result slots."""
        self.rpc_broadcast_mq.enqueue((func_name, *args))
        pending = _PendingKvAggregation(
            worker_outputs=[None] * self.proc_num,
            started_at=time.monotonic(),
        )
        self._pending_kv_aggregation = pending
        return pending

    def call_func_with_aggregation(
        self, func_name: str, *args, timeout: float | None = None
    ):
        """RPC call with KV output aggregation across all workers.

        At most one aggregation is outstanding. The first call starts it;
        subsequent calls non-blockingly drain its per-rank replies. Once a batch
        is complete, the next batch is started before returning the completed
        result, keeping one poll in flight without delaying every other engine
        step. A missing rank leaves the current aggregation open and returns
        ``None``. ``timeout`` is only the age after which it is logged.

        Args:
            func_name: Method name to invoke on each worker's runner.
            timeout: Seconds an incomplete aggregation may age before logging;
                ``None`` reads ``ATOM_KV_AGG_STALL_S`` (10 s by default).

        Returns:
            Aggregated :class:`KVConnectorOutput`, or ``None`` while the
            current aggregation is still missing ranks.
        """
        if self.kv_output_aggregator is None:
            self.kv_output_aggregator = KVOutputAggregator(world_size=self.proc_num)

        logger.debug(f"{self.label}: call_func_with_aggregation {func_name} {args}")
        pending = self._pending_kv_aggregation
        if pending is None:
            pending = self._start_kv_aggregation(func_name, args)

        # Each rank has its own queue, so later ranks can be consumed while
        # an earlier rank is still missing. Replies are drain-once and carry
        # no generation identifier, so they belong to this outstanding
        # aggregation until it closes.
        for rank, output_queue in enumerate(self.kv_outputs_queues):
            if pending.worker_outputs[rank] is not None:
                continue
            try:
                pending.worker_outputs[rank] = output_queue.get_nowait()
            except queue.Empty:
                continue

        missing = pending.missing_worker_ranks()
        if missing:
            if timeout is None:
                timeout = self._kv_agg_stall_s
            waited = time.monotonic() - pending.started_at
            if timeout > 0 and waited >= timeout and not pending.wait_warning_logged:
                logger.error(
                    "%s: KV aggregation still waiting for workers %s after %.1fs; "
                    "their thread stacks follow, then this process's",
                    self.label,
                    self._worker_names(missing),
                    waited,
                )
                pending.wait_warning_logged = True
                self._dump_worker_stacks(missing)
                # And this process's own: whether the loop that kept polling
                # was idle, waiting on another stage, or holding back requests
                # is what tells a stuck worker from one starved of work.
                faulthandler.dump_traceback(all_threads=True)
            return None

        kv_output = self.kv_output_aggregator.aggregate(
            worker_outputs=[
                output for output in pending.worker_outputs if output is not None
            ]
        )
        self._pending_kv_aggregation = None
        # Keep the completion query pipelined: workers can produce this next
        # snapshot while EngineCore processes the completed one and executes
        # the following forward. This still leaves exactly one outstanding RPC.
        self._start_kv_aggregation(func_name, args)
        logger.debug(f"Aggregated KV output: {kv_output}")
        return kv_output

    def _worker_names(self, ranks: list[int]) -> list[str]:
        """`ranks` with their pids: under PP every stage's manager has a rank 0,
        and the pid is what ties a rank to the stack dump that follows."""
        procs = getattr(self, "procs", [])
        return [
            f"{r} (pid {procs[r].pid})" if r < len(procs) else str(r) for r in ranks
        ]

    def _dump_worker_stacks(self, ranks: list[int]) -> None:
        """Have each of `ranks` write its thread stacks to the server log.

        Read-only for the worker: faulthandler prints from the signal handler
        and the interrupted thread carries on. Best effort, so a rank that has
        just exited only costs this line.
        """
        procs = getattr(self, "procs", [])
        for rank in ranks:
            pid = procs[rank].pid if rank < len(procs) else None
            if pid is None:
                continue
            try:
                os.kill(pid, STACK_DUMP_SIGNAL)
            except OSError as exc:
                logger.warning(
                    "%s: no stack dump from worker %d (pid %d): %s",
                    self.label,
                    rank,
                    pid,
                    exc,
                )

    def monitor_procs(self):
        self_ref = weakref.ref(self)
        procs = self.procs
        self.keep_monitoring = True

        def monitor_engine_cores():
            sentinels = [proc.sentinel for proc in procs]
            remote = self.remote_ranks
            # Ranks on other nodes report through the store, not a sentinel.
            while not (
                died := multiprocessing.connection.wait(
                    sentinels, timeout=None if remote is None else remote.poll_s
                )
            ):
                mgr = self_ref()
                if mgr is None or not mgr.still_running:
                    return
                if failure := remote.failure():
                    break
            _self = self_ref()
            if not _self or not _self.keep_monitoring:
                return
            if died:
                dead_proc = next(proc for proc in procs if proc.sentinel == died[0])
                dead_proc.join(timeout=5)
                # Before exit() empties self.procs and stops every other rank,
                # so a collective_rpc in flight can still name the one that died.
                _self._dead_ranks[procs.index(dead_proc)] = dead_proc.exitcode
                logger.error(
                    f"{self.label}: [{dead_proc.name}] proc died unexpectedly "
                    f"(exitcode={dead_proc.exitcode}), shutting down.",
                )
            else:
                logger.error(
                    f"{self.label}: TP ranks on another node stopped ({failure}), "
                    "shutting down."
                )
            # Notify the frontend before exit() can block draining GPU work.
            # A live EngineCore process alone does not imply healthy runners.
            try:
                callback = getattr(_self, "on_worker_failure", None)
                if callback is not None:
                    callback()
            except Exception:
                logger.exception("Failed to report ModelRunner death")
            _self.exit()

        Thread(
            target=monitor_engine_cores, daemon=True, name=f"{self.runner_label}Monitor"
        ).start()
