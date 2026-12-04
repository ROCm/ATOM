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

Whether a deployment has a doorbell is one decision (`enabled`), read from the
config alone, so the engine that serves the channel, the workers that ring it
and the load wait that consumes the rings (`load_wait.load_wait_hook`) agree.
The engine binds the channel before it starts its workers (`serve`, which hands
them its address in the config and owns it until `DoorbellChannel.close`), and
every worker connects to it (`connect`); one socket serves the engine's every
worker.

Rings coalesce in a worker: after one ring, the next one is sent only once the
worker has answered a completion query (`rearm`, called by the offload worker's
`get_finished` before it drains its completion sets), so a burst of completions
costs one message, and none is lost: a completion recorded after `rearm` either
is in that query's answer or rings again. In the engine process the offload
load wait installs the local doorbell (`load_wait.OffloadLoadWait`) and counts
the rings (`rings`). Uninstalled, `ring` is a no-op.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import partial

import zmq

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.utils import envs, get_engine_inbound_addr, make_zmq_socket
from atom.utils.zmq_push import PushSender

_lock = threading.Lock()
_send: Callable[[], None] | None = None
_coalesce = True
_rung = False
_rings = 0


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
    global _send, _coalesce, _rung
    with _lock:
        _send = send
        _coalesce = coalesce
        _rung = False


def ring() -> None:
    """Announce progress (a load finished or failed); coalesced, never raises.

    The send runs under the lock, so one send at a time reaches the installed
    sender, from however many threads ring; it never waits (a worker's is a
    non-blocking push, the engine's an event set)."""
    global _rung, _rings
    with _lock:
        if _send is None or _rung:
            return
        # Counted before the send: whoever is woken by it sees the count.
        _rings += 1
        try:
            _send()
        except Exception:  # noqa: BLE001 - a lost doorbell only costs latency
            return
        _rung = _coalesce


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
    that rings this process's doorbell on every message, until `close`."""

    def __init__(self, addr: str):
        self.addr = addr
        self._ctx = zmq.Context(io_threads=1)
        self._socket = make_zmq_socket(self._ctx, addr, zmq.PULL)
        self._listener = threading.Thread(
            target=self._ring_on_every_message, name="kv_progress_doorbell", daemon=True
        )
        self._listener.start()

    def _ring_on_every_message(self) -> None:
        try:
            while True:
                self._socket.recv()
                ring()
        except zmq.ContextTerminated:
            self._socket.close(linger=0)

    def close(self) -> None:
        # Ends the listener's recv; returns once it has closed its socket.
        self._ctx.term()
        self._listener.join()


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


def connect(addr: str | None) -> None:
    """Install this worker's doorbell: a push to the engine's channel
    (`serve`). None where no ATOM engine serves one (a frontend's own engine
    runs the workers): no doorbell."""
    if addr is None:
        return
    install(partial(PushSender(addr).send_bytes, b""))
