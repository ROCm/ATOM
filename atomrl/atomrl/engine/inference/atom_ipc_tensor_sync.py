# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One ATOM same-GPU weight sync (``weight_sync.backend: ipc_tensors``), fed a round at a time.

ATOM's ``load_weights_via_ipc_tensors(core_mgr, rounds)`` takes the rounds as an iterable, each
``{device_key: [(name, handle)]}``, and asks for the next only once every runner has written the
last. The rounds come from the trainer over Ray, one call per round, so the load runs on a thread
of its own here, reading the rounds from a queue: `push` hands one over and returns once ATOM has
written it (it asks for the next), which is when the trainer may free that round's tensors.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any


class IpcTensorSync:
    _END, _ABORT = object(), object()

    def __init__(self, core_mgr: Any, load: Callable[[Any, Any], int] | None = None):
        if load is None:
            from atom.rollout.weight_sync import load_weights_via_ipc_tensors as load
        self._rounds: queue.Queue = queue.Queue()
        self._taken: queue.Queue = queue.Queue()
        self._result: int | None = None
        self._error: BaseException | None = None
        session = getattr(core_mgr, "weight_sync_session", None)

        def rounds():
            while True:
                item = self._rounds.get()
                if item is self._END:
                    return
                if item is self._ABORT:
                    raise RuntimeError("the trainer aborted this weight sync")
                yield item
                self._taken.put(
                    True
                )  # ATOM asks for the next round: this one is written

        def run():
            try:
                # Another sync must not interleave with this one's rounds.
                with nullcontext() if session is None else session():
                    self._result = load(core_mgr, rounds())
            except BaseException as e:  # noqa: BLE001 - re-raised by push / finish
                self._error = e
            finally:
                self._taken.put(False)

        self._thread = threading.Thread(
            target=run, daemon=True, name="atom-ipc-tensor-sync"
        )
        self._thread.start()

    def push(self, handles: dict, timeout: float = 1800.0) -> None:
        """Hand ATOM one round and return once it is written."""
        self._rounds.put(handles)
        if not self._taken.get(timeout=timeout):
            self._thread.join(timeout)
            raise RuntimeError("the IPC tensor weight sync failed") from self._error

    def finish(self, timeout: float = 1800.0) -> int:
        """Complete the sync (ATOM's final empty round); the parameters each runner wrote."""
        self._rounds.put(self._END)
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("the IPC tensor weight sync did not complete")
        if self._error is not None:
            raise RuntimeError("the IPC tensor weight sync failed") from self._error
        return int(self._result or 0)

    def abort(self, timeout: float = 600.0) -> None:
        """Stop a sync part-way: ATOM discards what it took of it."""
        self._rounds.put(self._ABORT)
        self._thread.join(timeout)
