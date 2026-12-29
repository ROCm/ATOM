# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Worker -> engine doorbell for KV transfer progress.

A worker answers the engine's completion query (`async_proc_aggregation`) only
when the engine asks, and the engine asks after each forward. A tier load that
lands while the engine is scheduling is therefore seen one forward late. The
doorbell lets the thread that finished the load say so at once: it pushes one
empty message on the doorbell's own channel, the engine's listener rings the
engine's own doorbell, which sets the engine's KV progress event, and the
engine then asks for the completions as usual. The doorbell carries no
completion data; the aggregation protocol (one outstanding query, drain-once
replies, TP quorum in `KVOutputAggregator`) is unchanged.

Whether there is a doorbell is the engine's decision alone: one whose step
runs the load wait that consumes the rings (`EngineCore.runs_step_hooks`)
where the deployment has one (`enabled`, which `load_wait.load_wait_hook`
reads too). It binds the channel before it starts its workers (`serve`, which
hands them its address in the config and owns it until `DoorbellChannel.close`);
a worker rings exactly where it was handed an address (`connect`), so no
worker reads the env or the connector for it. One socket serves the engine's
every worker.

Rings coalesce in a worker: after one ring, the next one is sent only once the
worker has answered a completion query (`rearm`, called by the offload worker's
`get_finished` before it drains its completion sets), so a burst of completions
costs one message, and none is lost: a completion recorded after `rearm` either
is in that query's answer or rings again. In the engine process the offload
load wait installs the local doorbell (`load_wait.OffloadLoadWait`) and counts
the rings (`rings`); on a pipeline's head, which has no channel to its workers,
`pp_loads_between.LoadsBetween` does, for the lease renewals of its own process.
Uninstalled, `ring` is a no-op.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import partial

import zmq

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.utils import envs, get_engine_inbound_addr, make_zmq_socket
from atom.utils.zmq_push import PushSender

# Guards the state below and nothing else: no call is made under it, so a
# signal handler never runs while it is held, and no thread holding it waits.
_lock = threading.Lock()
_send: Callable[[], None] | None = None
_coalesce = True
_rung = False
_rings = 0
# The engine channel this worker's installed sender pushes to (`connect`).
_connected: str | None = None
# How often a channel's listener looks for its stop (`DoorbellChannel.close`),
# as the worker-output receivers do (`AsyncIOProcManager`); a message ends the
# poll at once.
_LISTENER_STOP_POLL_MS = 1000


def enabled(config) -> bool:
    """Whether this deployment has a KV progress doorbell: the offload load
    wait is on (`ATOM_OFFLOAD_LOAD_EVENT_WAIT`) and the configured offload tier
    loads early, the only one whose rings the engine consumes."""
    return bool(envs.ATOM_OFFLOAD_LOAD_EVENT_WAIT) and KVConnectorFactory.loads_early(
        config
    )


def install(send: Callable[[], None] | None, *, coalesce: bool = True) -> None:
    """Set (or with None clear) how this process sends the doorbell.

    `coalesce=False` where nothing calls `rearm` (the engine process, whose
    doorbell is a local event set, cheap to repeat)."""
    global _send, _coalesce, _rung, _connected
    with _lock:
        _send = send
        _coalesce = coalesce
        _rung = False
        _connected = None


def ring() -> None:
    """Announce progress (a load finished or failed); coalesced, never raises.

    The send runs outside the lock: an installed sender that several threads
    may reach at once serializes itself (`connect`'s)."""
    global _rung, _rings
    with _lock:
        if _send is None or _rung:
            return
        _rung = _coalesce
        # Counted before the send: whoever is woken by it sees the count.
        _rings += 1
        send = _send
    try:
        send()
    except Exception:  # noqa: BLE001 - a lost doorbell only costs latency
        with _lock:
            _rung = False
            _rings -= 1


def rearm() -> None:
    """Allow the next ring. Called before a completion query drains, so every
    completion is either in that answer or rings again."""
    global _rung
    with _lock:
        _rung = False


def rings() -> int:
    """How many rings this process has sent: a reader that remembers the count
    it last saw can tell a ring from any other wake of the same event."""
    with _lock:
        return _rings


def installed() -> bool:
    return _send is not None


class DoorbellChannel:
    """The engine's end of the doorbell channel: a bound socket and the thread
    that rings this process's doorbell on every message, until `close`.

    The listener alone owns the socket and its context, and releases both on
    its way out, however it leaves."""

    def __init__(self, addr: str):
        self.addr = addr
        self._ctx = zmq.Context(io_threads=1)
        self._socket = make_zmq_socket(self._ctx, addr, zmq.PULL)
        self._stop = threading.Event()
        self._listener = threading.Thread(
            target=self._ring_on_every_message, name="kv_progress_doorbell", daemon=True
        )
        self._listener.start()

    def _ring_on_every_message(self) -> None:
        try:
            while not self._stop.is_set():
                if self._socket.poll(_LISTENER_STOP_POLL_MS):
                    self._socket.recv()
                    ring()
        finally:
            self._socket.close(linger=0)
            self._ctx.term()

    def close(self) -> None:
        """Stop the listener; it closes the channel on its own. Waits for
        nothing: `EngineCore.exit` may run in the SIGTERM handler on the main
        thread, interrupting a frame that holds a lock the listener's ring is
        waiting for (the engine doorbell's event)."""
        self._stop.set()


def serve(config) -> DoorbellChannel | None:
    """Open the engine's doorbell channel where the deployment has one
    (`enabled`), before its workers start, and hand them its address
    (`config.kv_progress_doorbell_addr`). The caller owns the channel."""
    if not enabled(config):
        return None
    remote_host = (
        config.parallel_config.data_parallel_master_ip
        if config.is_multinode_tp
        else None
    )
    channel = DoorbellChannel(get_engine_inbound_addr(remote_host))
    config.kv_progress_doorbell_addr = channel.addr
    return channel


def connect(addr: str | None) -> bool:
    """Install this worker's doorbell, a push to the engine's channel
    (`serve`), once a process; whether the worker has one. None where no
    engine serves one (an engine that runs no step hooks, a frontend's own
    engine): no doorbell.

    Rung from several threads (the load pool's, or the main thread through a
    done callback), the push takes one send at a time; the worker's `exit`
    never rings, so no signal handler waits on that lock."""
    global _connected
    if addr is None:
        return False
    if _connected == addr:
        return True
    install(_one_at_a_time(partial(PushSender(addr).send_bytes, b"")))
    with _lock:
        _connected = addr
    return True


def _one_at_a_time(send: Callable[[], None]) -> Callable[[], None]:
    lock = threading.Lock()

    def serialized() -> None:
        with lock:
            send()

    return serialized
