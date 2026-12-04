# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a backend provides to run the conformance kit.

A harness owns the stand-in for the backend's server (fakes over the
transport, or a real server on a CPU transport) and can steer it. The kit
never looks inside the backend: everything it checks goes through `mp.api`
calls and these hooks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from .. import api


class Harness(Protocol):
    """Builds backends over a steerable server stand-in."""

    # -- construction --------------------------------------------------------

    def make_lookup(self) -> api.LookupBackend:
        """A connected scheduler-side backend."""

    def make_transfer(
        self,
        *,
        world_size: int = 1,
        worker_id: int = 0,
        tp_replicas: int = 1,
        dcp_shards: int = 1,
        native_state: api.NativeStateSpec | None = None,
    ) -> api.TransferBackend:
        """A connected worker-side backend for one rank, before `register`."""

    def fence(self) -> Any:
        """A producer fence to pass to ``submit_*`` (any object the backend
        accepts; it is never waited on by the stand-in)."""

    # -- lookups ---------------------------------------------------------------

    def lookups_sent(self, session: str) -> int:
        """Lookups for ``session`` that reached the server stand-in."""

    def ack(self, session: str, *, fail: bool = False) -> None:
        """Let the server acknowledge the session's outstanding lookup, or
        fail it before the server took it."""

    def answer(self, session: str, hit_chunks: int, *, fail: bool = False) -> None:
        """Let the server answer the session's status query with
        ``hit_chunks`` chunks, or fail that query."""

    def released(self, session: str) -> list[tuple[int, int]]:
        """Token ranges whose read locks the backend released for ``session``."""

    # -- transfers -------------------------------------------------------------

    def complete(
        self,
        handle: api.TransferHandle,
        *,
        ok: bool = True,
        ranges: Sequence[tuple[int, int]] = (),
    ) -> None:
        """Finish the transfer behind ``handle``; ``ranges`` are reported as
        completed sub-ranges first."""

    def sent_block_ids(self, handle: api.TransferHandle) -> list[list[int]]:
        """The per-engine-group block ids the backend sent for ``handle``."""

    def fail_next_submit(self) -> None:
        """Make the transport raise on the next transfer submission. The
        backend cannot prove the request did not reach the server, so it must
        not report it as refused."""

    def release_backend_references(self) -> None:
        """Let the backend drop what it keeps of finished transfers (for
        LMCache: the next submission). Called before `releasable` checks,
        also after ``close``; the harness drops its own references to the
        transfers too."""

    def server_submitters(
        self, world_size: int, tp_replicas: int, dcp_shards: int
    ) -> list[int] | None:
        """The ranks the server keys a group's objects by, if it can say."""


__all__ = ["Harness"]
