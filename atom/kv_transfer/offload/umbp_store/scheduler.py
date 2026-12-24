# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Scheduler side of the UMBP offload.

The policy, the digest-carrying requests and the paced save retries are the
store-agnostic :class:`KVStoreOffloadScheduler`'s. This module answers the one
question it asks a transport, how much of a prompt the server holds. Unlike a
Mooncake Store: one server instead of pools, no read leases (a UMBP lookup
holds nothing, so nothing is renewed before a load; the base dispatches it as
it is), and no cross-client taint marker (see :mod:`.taint`): a worker's mark
reaches this scheduler with the load terminals instead (`connector_completion`).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from atom.kv_transfer.disaggregation.types import ConnectorCompletion
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import validated_kv_role
from atom.kv_transfer.offload.kv_store import scheduler as _store_scheduler
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.kv_store.scheduler import (
    LOOKUP_BACKOFF_S,
    LOOKUP_RECONNECT_INTERVAL_S,
    KVStoreOffloadScheduler,
    LookupWarnings,
    StoreLookupBase,
    pause_lookups,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.client import UMBPStoreClient
from atom.kv_transfer.offload.umbp_store.config import (
    UMBPStoreOffloadConfig,
    check_engine_compatibility,
    parse_umbp_store_config,
    store_namespace,
)

logger = logging.getLogger("atom")


def require_monotonic_clock_id() -> str:
    """The boot ID the saves are timed on, or a refusal to start without one."""
    return _store_scheduler.require_monotonic_clock_id("the UMBP offload")


class _ServerLookup(StoreLookupBase):
    """The chunked scheduler's lookup client, answered by the UMBP server.

    One ``batch_exists`` per call (split into batches by the client); it grants
    nothing, so a chunk found may be evicted before its load, whose
    all-or-nothing get then fails.

    UMBP answers a failed RPC as every key absent, so a lookup cannot tell a
    server that did not answer from one that holds nothing: that costs a miss,
    never a wrong hit. Each call waits at most ``lookup_timeout_ms``
    and then answers every key absent too. A lookup answers None, which the
    scheduler retries later, when it got no answer it can use: the call
    raised, it took the whole deadline, or the server is not asked for a
    while (``_client_to_ask``) because it could not be reached or its last
    lookup raised or was slow.

    A server this process has marked (:mod:`.taint`) holds nothing for the
    lookups. The workers, which mark it in their own processes, refuse their
    own loads either way; this process marks it once a load terminal reports
    that a worker did (`UMBPStoreOffloadScheduler.connector_completion`).

    The client is opened on the first lookup, not at construction: every PP
    stage builds a scheduler, and only the head ever schedules. A lookup
    blocks the scheduler thread, so a server the scheduler cannot reach, or
    whose lookup raised or was slow, is not asked for a while
    (``LOOKUP_RECONNECT_INTERVAL_S``, ``LOOKUP_BACKOFF_S``).
    """

    def __init__(
        self,
        cfg: UMBPStoreOffloadConfig,
        *,
        namespace: str,
        world: int,
        chunk_tokens: int,
    ) -> None:
        super().__init__(namespace=namespace, world=world, chunk_tokens=chunk_tokens)
        self._cfg = cfg
        self.client: UMBPStoreClient | None = None
        self.paused_until = 0.0
        self._warnings = LookupWarnings("UMBP offload")

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
        """Tokens of ``seq``'s prompt prefix the server holds on every rank.

        None, not 0, when the server could not be asked: the scheduler retries
        a non-answer later, where a 0 would be remembered as a miss.
        """
        debug = logger.isEnabledFor(logging.DEBUG)
        started = time.perf_counter() if debug else 0.0
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        chunks = len(hashes) // DIGEST_BYTES
        if not chunks:
            return 0
        if taint.reason(self._cfg.address) is not None:
            return 0
        client = self._client_to_ask()
        if client is None:
            return None
        keys = self._rank_keys(hashes, 0, chunks)
        asked_at = time.monotonic()
        try:
            present = client.exists(keys)
        except Exception as exc:  # noqa: BLE001  # the server is not asked a while
            self._warn(
                "the UMBP server at %s failed a lookup of %d keys; it is not "
                "asked for %.0fs",
                self._cfg.address,
                len(keys),
                pause_lookups(self, LOOKUP_BACKOFF_S, asked_at),
                exc_info=exc,
            )
            return None
        waited_ms = (time.monotonic() - asked_at) * 1000
        if waited_ms >= self._cfg.lookup_timeout_ms:
            # Past the deadline Mori answers every key absent: not an answer.
            self._warn(
                "the UMBP server at %s took %.0f ms to answer a lookup of %d "
                "keys (lookup_timeout_ms=%d); it is not asked for %.0fs",
                self._cfg.address,
                waited_ms,
                len(keys),
                self._cfg.lookup_timeout_ms,
                pause_lookups(self, LOOKUP_BACKOFF_S, asked_at),
            )
            return None
        # Per rank, the run of chunks from chunk 0 the server holds. Every key
        # is answered, so `held` is the whole answer.
        held, _ = self._rank_prefixes(present, chunks)
        hit_chunks = min(held)
        self._count_lookup(sum(n - hit_chunks for n in held))
        hit = hit_chunks * self._chunk_tokens
        if debug:
            logger.debug(
                "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d keys=%d hit=%d elapsed_ms=%.2f",
                lookup_id,
                chunks,
                len(keys),
                hit,
                (time.perf_counter() - started) * 1000,
            )
        return hit

    def clear_lookup_status(self, lookup_id: str) -> None:
        """Nothing to release: a UMBP lookup holds nothing."""

    def _client_to_ask(self) -> UMBPStoreClient | None:
        """The client, connecting it if needed; None while paused or when it
        cannot connect (which pauses it)."""
        if time.monotonic() < self.paused_until:
            return None
        if self.client is not None:
            return self.client
        started = time.monotonic()
        try:
            # Lookups only: no memory is registered.
            self.client = UMBPStoreClient(
                address=self._cfg.address,
                startup_timeout_ms=self._cfg.startup_timeout_ms,
                lookup_timeout_ms=self._cfg.lookup_timeout_ms,
            )
        except Exception:
            pause = pause_lookups(self, LOOKUP_RECONNECT_INTERVAL_S, started)
            logger.warning(
                "UMBP offload: the scheduler cannot reach the server at %s; "
                "lookups do not ask it for the next %.0fs",
                self._cfg.address,
                pause,
                exc_info=True,
            )
            return None
        logger.info("UMBP offload: scheduler lookups use %s", self._cfg.address)
        return self.client

    def _warn(self, message: str, *args: Any, exc_info: Any = None) -> None:
        """At most one warning per `LOOKUP_WARNING_INTERVAL_S`."""
        self._warnings.warn(self._cfg.address, message, *args, exc_info=exc_info)


class UMBPStoreOffloadScheduler(KVStoreOffloadScheduler):
    """Chunked offload scheduling with a UMBP standalone server as the tier."""

    LABEL = "UMBP offload"

    def __init__(self, config: Any) -> None:
        kvc = config.kv_transfer_config or {}
        validated_kv_role(kvc)
        cfg = parse_umbp_store_config(kvc)
        check_engine_compatibility(cfg, config)
        require_monotonic_clock_id()
        world = offcfg.lmcache_replica_world_size(config)
        namespace = store_namespace(config, cfg.chunk_tokens)
        super().__init__(
            config,
            store_cfg=cfg,
            namespace=namespace,
            world=world,
            lookup_client=_ServerLookup(
                cfg, namespace=namespace, world=world, chunk_tokens=cfg.chunk_tokens
            ),
            endpoint=f"server={cfg.address}",
        )
        self._address = cfg.address

    def connector_completion(self, completion: ConnectorCompletion) -> bool | None:
        """Take a load's trust report (:data:`.taint.TRUST_CHANNEL`), else the
        base's channels.

        A failed report means a worker of this engine loads nothing more from
        the server (a put raised there): mark it in this process too, so the
        lookups report no hit from it and no later request waits on a load
        that rank would refuse. A handled report is not a save terminal.
        """
        if completion.channel != taint.TRUST_CHANNEL:
            return super().connector_completion(completion)
        if not completion.succeeded and taint.mark(
            self._address, "a worker of this engine loads nothing more from it"
        ):
            logger.error(
                "UMBP offload: a worker of this engine loads nothing more from the "
                "server at %s (a put raised there); this engine's lookups report "
                "no hit from it from now on. Restart the server, then the engine, "
                "to load from it again",
                self._address,
            )
        return None


__all__ = ["UMBPStoreOffloadScheduler", "require_monotonic_clock_id"]
