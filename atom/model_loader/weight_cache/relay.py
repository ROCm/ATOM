# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A launch across nodes (`dp_spans_nodes`) has a daemon on each node and
one main process that hears `load`, its coordinator's
(`session._load_across`). That one asks its own node's daemon, and reaches
its engines on every node: the first engine of each other node asks that
node's."""

from __future__ import annotations

import contextlib
import select
import socket
import threading

from atom.model_loader.weight_cache.transport import PROTOCOL, _recv, _send


class NodeLoad:
    """One node's part of its launch's `load`, asked of that node's daemon
    (``session``: the launch's there) by a process of the launch on it. The
    daemon gets ready to write with the servers serving on, and writes once
    it is told that they are stopped (`go`). ``said``: None until it
    answers, then ``{"ready": True}``, then its answer to the load (``why``:
    [] done), or ``gone``: it does not answer (``unreachable``: nor could it
    be asked)."""

    def __init__(self, session: dict, model: str):
        self.said: dict | None = None
        self._go: bool | None = None
        self._told = threading.Event()
        threading.Thread(
            target=self._ask,
            args=(session, model),
            name="weight-cache-node",
            daemon=True,
        ).start()

    def _ask(self, session: dict, model: str) -> None:
        # ``stops_itself``: the launch, which stops its servers for this load.
        request = {"v": PROTOCOL, "cmd": "load", "model": model}
        request["stops_itself"] = session["launch"]
        asked = False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(30)
                sock.connect(session["socket"])
                sock.settimeout(None)  # a load takes as long as loading
                _send(sock, request)
                asked = True
                said = _recv(sock)
                if said.get("ready"):
                    self.said = said
                    # Until told to go. A daemon that speaks first has given
                    # up waiting, or gone: what it said is its answer.
                    while not self._told.wait(0.5):
                        if select.select([sock], [], [], 0)[0]:
                            break
                    else:
                        with contextlib.suppress(OSError):  # it just did
                            _send(sock, {"go": self._go})
                    said = _recv(sock)
        except Exception as e:  # noqa: BLE001 - told to the node that asked
            why = f"its daemon does not answer: {e!r}"
            said = {"why": [why], "gone": True, "unreachable": not asked}
        self.said = said

    def go(self, ok: bool) -> None:
        """The launch's servers are stopped: write (``ok`` False: give up)."""
        if not self._told.is_set():
            self._go = ok
            self._told.set()


# This process's (the engine that asks its node's daemon), while one is asked.
_load: NodeLoad | None = None


def node_load(config, do: str, model: str | None, ok: bool) -> dict | None:
    """An engine's part of `session._load_across`. ``do``: ``load`` (have
    this node's daemon get ready to write ``model``), ``go`` (write, or with
    ``ok`` false give up) or ``said``. Returns what that daemon has said so
    far; None: not this engine's to ask, which is the first engine of a node
    other than the coordinator's."""
    global _load
    pc = config.parallel_config
    session = config.weight_cache_session
    mine = pc.data_parallel_rank_local == 0 and pc.data_parallel_rank
    if not (session and mine):
        return None
    if do == "load":
        if _load is not None:
            _load.go(False)  # one given up on, still waiting
        _load = NodeLoad(session, model)
    elif do == "go" and _load is not None:
        _load.go(ok)
    return _load and (_load.said or {})
