# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Worker side of the UMBP offload.

The windowed put/get loop through the transfer pool and its completion
protocol are the store-agnostic :class:`KVStoreOffloadConnector`'s. A packed
chunk moves through:

* save: KV blocks --pack, copy--> a slot of the registered transfer pool
  --``batch_put_from_ptr``--> the standalone server;
* load: server --``batch_get_into_ptr``--> a pool slot --copy, unpack--> KV
  blocks.

The pool is in the worker GPU's HBM, registered with the server, which copies
to and from it through HIP IPC before it answers each call. What is UMBP's own:

* A slot returns to the pool once its call returned, whatever it answered:
  the server copied before answering. Only a call that raised leaves its slots
  quarantined, and the pool's memory then outlives the worker (``pool.close``).
* A put that raised may also leave the server copying from a slot into an
  object; this worker then loads nothing more from the server and marks it in
  this process (``_distrust_store``, :mod:`.taint`). The mark is this
  process's only: other worker processes and other engines are not told.
* No groups: each rank's object of a chunk is put, and evicted, on its own.
* UMBP has no remove by key: the startup probe's object stays on the server
  until it is evicted.

Kimi-K3 adds its KDA state tier (`K3StateTierWorkerMixin`): one image object
per boundary and PP stage, moved through image-sized lanes carved from the
same registered pool (`umbp_store.state_staging_mib`; :mod:`.state`), so the
worker still registers one region. Each stage puts and gets its images to the
server its own process connects to, with ``umbp_store.state_load_workers``
load threads and one lane per image thread.

A load's unpacks and the images' copies run on copy streams of the copying
threads' own (`TierCopyStream`; ``ATOM_UMBP_COPY_STREAM=0`` puts them back on
the forward's stream), completed by one reaper per worker, shared by both
legs.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

import torch

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.hybrid.kimi_k3.state_face import K3StateTierWorkerMixin
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier
from atom.kv_transfer.offload.kv_store import pool as _store_pool
from atom.kv_transfer.offload.kv_store.client import CallRefused
from atom.kv_transfer.offload.kv_store.keys import probe_key
from atom.kv_transfer.offload.kv_store.pool import Slot
from atom.kv_transfer.offload.kv_store.worker import (
    KVStoreOffloadConnector,
    _synchronize,
)
from atom.kv_transfer.offload.metadata import LMCacheReqMeta
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.client import UMBPStoreClient
from atom.kv_transfer.offload.umbp_store.config import (
    DEFAULT_STATE_LOAD_WORKERS,
    KEY_PREFIX,
    STATE_STORE_WORKERS,
    UMBP_LAYOUTS,
    UMBPStoreOffloadConfig,
    check_engine_compatibility,
    endpoint_key,
    parse_umbp_store_config,
    rank_nodes,
    store_namespace,
)
from atom.kv_transfer.offload.umbp_store.scheduler import require_monotonic_clock_id
from atom.kv_transfer.offload.umbp_store.state import (
    StateStagingPool,
    UMBPStateCodec,
    state_namespace,
)
from atom.utils import envs

logger = logging.getLogger("atom")

# Seconds between two startup probe puts while the server answers False.
_PROBE_RETRY_INTERVAL_S = 0.5
# Seconds between two `[OFFLOAD-STATE-STATS]` lines of a Kimi-K3 worker.
_STATE_STATS_INTERVAL_S = 60.0


class TransferSlotPool(_store_pool.TransferSlotPool):
    """The transfer slots of one UMBP worker, registered with its server.

    A standalone client deregisters all of its memory at once, so the pool is
    the only region the worker registers.
    """

    LABEL = "UMBP offload"
    SETTING_PREFIX = "umbp_store."


class UMBPStoreOffloadConnector(K3StateTierWorkerMixin, KVStoreOffloadConnector):
    """Dense, M3 PAGE or Kimi-K3 offload worker backed by a UMBP standalone
    server; for Kimi-K3 it also hosts the KDA state tier (inert otherwise)."""

    LABEL = "UMBP offload"
    POOL_CLASS = TransferSlotPool
    _state_tier_log = "UMBP K3 offload"
    # Every copy -- a load's unpacks, a save's packs, the state images' --
    # runs on a copy stream of the copying thread's own (`_tier_copy_streams`),
    # ordered by events. On the forward's stream a load waited out the whole
    # forward backlog of the moment, window after window, and its synchronous
    # uploads and kernels, submitted from another thread, opened bubbles in a
    # PP pipeline. A forward kernel that needs every CU co-resident (M3's mono
    # decode) can now share the device with a copy kernel; a copy never waits
    # for a forward kernel to finish, only for its fence, so it does not hold
    # CUs such a kernel waits for. ``ATOM_UMBP_COPY_STREAM=0`` puts every copy
    # back on the forward's stream (`STAGES_ON_FORWARD_STREAM`).

    @classmethod
    def _tier_copy_streams(cls) -> bool:
        return envs.ATOM_UMBP_COPY_STREAM

    @classmethod
    def _kv_verify_enabled(cls) -> bool:
        return envs.ATOM_UMBP_KV_VERIFY

    @classmethod
    def _load_worker_count(cls, config: Any) -> int:
        """``OFFLOAD_LOAD_WORKERS`` when set; else as many KV load threads as
        image load threads (`_state_load_workers`): a Kimi-K3 tier hit is
        released only once both legs land, so neither leg's concurrency
        should cap the other's."""
        if os.environ.get("OFFLOAD_LOAD_WORKERS", "").strip():
            return envs.OFFLOAD_LOAD_WORKERS
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        return cls._state_load_workers(cls._parse_store_config(kvc))

    @staticmethod
    def _state_load_workers(cfg: UMBPStoreOffloadConfig) -> int:
        """Image load threads per stage: ``umbp_store.state_load_workers``,
        else ``ATOM_UMBP_STATE_LOAD_WORKERS``, else the default."""
        if cfg.state_load_workers is not None:
            return cfg.state_load_workers
        workers = envs.ATOM_UMBP_STATE_LOAD_WORKERS
        return DEFAULT_STATE_LOAD_WORKERS if workers is None else workers

    # -- the backend ------------------------------------------------------
    @classmethod
    def _parse_store_config(cls, kv_transfer_config: Any) -> Any:
        return parse_umbp_store_config(kv_transfer_config)

    @classmethod
    def _transfer_extra_bytes(cls, config: Any) -> int:
        """Kimi-K3's state staging lanes, carved from the transfer pool: one
        per image thread unless ``state_staging_mib`` says otherwise."""
        if offcfg.select_offload_layout(config) != "kimi_k3":
            return 0
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        cfg = cls._parse_store_config(kvc)
        return cfg.state_staging_bytes(
            cls._state_load_workers(cfg) + STATE_STORE_WORKERS
        )

    @staticmethod
    def _check_engine_compatibility(store_cfg: Any, config: Any) -> None:
        check_engine_compatibility(store_cfg, config)

    @staticmethod
    def _require_monotonic_clock_id() -> str:
        return require_monotonic_clock_id()

    @property
    def _permit_per_request_state(self) -> bool:
        """Kimi-K3's KDA state is skipped by its row codec: the state tier
        moves it. Every other layout refuses per-request state."""
        return offcfg.select_offload_layout(self._config) == "kimi_k3"

    def _build_codec(
        self, kv_caches: Any, transfer_tensors: Any, num_blocks: int | None
    ) -> Any:
        # The dense codec reads kv_caches (Kimi-K3's MLA rows too); the M3
        # codec the PAGE region map, which is where the NSA index cache is
        # published.
        return UMBP_LAYOUTS.build_codec(
            self._config,
            kv_caches,
            transfer_tensors,
            num_blocks,
            permit_per_request_state=self._permit_per_request_state,
        )

    def _store_namespace(self) -> str:
        return store_namespace(self._config, self.chunk_size)

    # -- Kimi-K3's state tier ---------------------------------------------
    def register_kv_caches(
        self, kv_caches: dict, transfer_tensors=None, num_blocks: int | None = None
    ) -> None:
        super().register_kv_caches(kv_caches, transfer_tensors, num_blocks)
        if not self._permit_per_request_state:
            return
        try:
            self._build_state_tier(transfer_tensors)
            if self._state_tier is None:
                raise RuntimeError(
                    "the UMBP offload stores Kimi-K3's MLA rows only beside its "
                    "KDA state tier, and this stage built none (see the warning "
                    "above)"
                )
        except BaseException:
            self.close()
            raise

    def _state_tier_rank_world(self) -> tuple[int, int]:
        # The KV leg's worker id: images and chunks of one stage share it.
        return self._rank, self._world

    def _state_abandon_window_s(self) -> float:
        return self._store_cfg.save_abandon_timeout_s

    def _make_state_tier(self, codec) -> StateOffloadTier:
        return StateOffloadTier(
            codec,
            load_workers=self._state_load_workers(self._store_cfg),
            store_workers=STATE_STORE_WORKERS,
            thread_name_prefix="umbp-state",
        )

    def _make_state_codec(self, backend, spec, entry_bytes: int, rank: int, world: int):
        """Lanes carved from the registered pool, one per image thread, the
        codec over them, and one image's round trip through the server before
        the tier goes up."""
        staging = StateStagingPool(
            self._pool.extra_view(),
            entry_bytes,
            lanes=self._state_load_workers(self._store_cfg) + STATE_STORE_WORKERS,
            setting=f"{KEY_PREFIX}state_staging_mib",
        )
        self._pool.add_extra_user(staging)
        codec = UMBPStateCodec(
            backend,
            staging,
            self,
            namespace=state_namespace(self._namespace, spec.layout_id),
            rank=rank,
            world=world,
            image_bytes=entry_bytes,
            copies=self._tier_copies(),
            read_window_s=self._source_read_window_s,
        )
        codec.probe(
            self._store_cfg.startup_timeout_ms / 1000.0, _PROBE_RETRY_INTERVAL_S
        )
        return codec

    # When the next `[OFFLOAD-STATE-STATS]` line is due; see `get_finished`.
    _next_state_stats_at = 0.0

    def get_finished(self):
        out = super().get_finished()
        self._maybe_log_state_stats()
        return out

    def _maybe_log_state_stats(self) -> None:
        """Once a minute, this stage's image traffic: stores by outcome (a
        refused put is a full server; past the read window, metadata that
        arrived too late), loads by outcome, touches and how many found the
        image gone, the lanes' waits (time added to a load's TTFT) and
        quarantine, and the oldest store still outstanding (a server that
        stopped answering: its data plane has no deadline)."""
        tier = self._state_tier
        if tier is None:
            return
        now = time.monotonic()
        if now < self._next_state_stats_at:
            return
        self._next_state_stats_at = now + _STATE_STATS_INTERVAL_S
        # The tier's own wait (queued behind other loads) is apart from the
        # lanes' (`lane_waits`): both are time added to a load's TTFT.
        stats = {**tier.codec.stats(), **tier.load_wait_stats()}
        logger.info(
            "[OFFLOAD-STATE-STATS] rank=%s %s oldest_store_s=%.1f",
            self._rank,
            " ".join(f"{name}={value}" for name, value in sorted(stats.items())),
            tier.oldest_store_age_s(),
        )

    def _log_state_tier_up(self, codec, entry_bytes: int, rank: int, layout_id: str):
        self._next_state_stats_at = time.monotonic() + _STATE_STATS_INTERVAL_S
        tier = self._state_tier
        logger.info(
            "%s: state tier up, image=%.2f MiB rank=%d world=%d lanes=%d "
            "(%d MiB) load_workers=%d store_workers=%d image_stream=%s "
            "state_namespace=%s layout=%s",
            self._state_tier_log,
            entry_bytes / (1 << 20),
            rank,
            self._world,
            codec._staging.capacity,
            self._pool.extra_bytes >> 20,
            tier.load_workers,
            tier.store_workers,
            codec._copies.mode,
            codec.namespace,
            layout_id,
        )

    def _select_endpoint(self, device: torch.device) -> str:
        """The server's address: one per node, whatever the GPU."""
        return self._store_cfg.address

    def _endpoint_log(self, endpoint: str) -> str:
        return f"server={endpoint}"

    def _open_client(self, endpoint: str) -> UMBPStoreClient:
        return UMBPStoreClient(
            address=endpoint,
            startup_timeout_ms=self._store_cfg.startup_timeout_ms,
            lookup_timeout_ms=self._store_cfg.lookup_timeout_ms,
        )

    def _store_marked(self, client: UMBPStoreClient, endpoint: str) -> bool:
        return taint.reason(endpoint) is not None

    def _refuse_loads_from_startup_mark(self, endpoint: str) -> None:
        self._refuse_loads_from_marked_server(endpoint, taint.reason(endpoint) or "")

    def _probe_store(
        self,
        client: UMBPStoreClient,
        pool: TransferSlotPool,
        namespace: str,
        rank: int,
    ) -> None:
        """Send one chunk of random bytes through the server and compare it back.

        An unregistered pool or an unreachable server otherwise shows up only
        as every lookup missing. A put answered False is asked again until
        ``umbp_store.startup_timeout_ms`` has passed: a server still
        registering its memory answers False to early puts. A slot whose call
        raised stays quarantined when startup gives up. UMBP cannot remove by
        key, so the probe's object stays on the server until it is evicted:
        one chunk per worker start. Under ``umbp_store.lookup_addresses`` the
        rank's endpoint beacon (`endpoint_key`) is put too, once per rank.
        """
        key = probe_key(namespace, rank, uuid.uuid4().hex)
        nbytes = pool.chunk_bytes
        # The probe's slots no copy may still reach.
        leased: list[Slot] = []
        try:
            [source] = pool.acquire("save", 1)
            leased.append(source)
            [target] = pool.acquire("load", 1)
            leased.append(target)
            source.tensor.copy_(
                torch.randint(
                    0, 256, (nbytes,), dtype=torch.uint8, device=source.tensor.device
                )
            )
            target.tensor.zero_()
            _synchronize(pool.device)
            deadline = time.monotonic() + self._store_cfg.startup_timeout_ms / 1000.0
            while True:
                [stored] = self._probe_call(
                    pool,
                    leased,
                    source,
                    lambda: client.put([key], [source.ptr], [nbytes]),
                    # A put that raised may still be read by the server.
                    on_raise=self._distrust_store,
                )
                if stored or time.monotonic() >= deadline:
                    break
                time.sleep(_PROBE_RETRY_INTERVAL_S)
            if not stored:
                raise RuntimeError(
                    f"UMBP startup probe: the server at {client.address} did not "
                    f"store a {nbytes}-byte chunk within "
                    f"{KEY_PREFIX}startup_timeout_ms="
                    f"{self._store_cfg.startup_timeout_ms} (full, still "
                    "starting, or the pool is not registered?)"
                )
            [present] = client.exists([key])
            if not present:
                raise RuntimeError(
                    "UMBP startup probe: a chunk just put is not on the server "
                    f"at {client.address}"
                )
            [read] = self._probe_call(
                pool,
                leased,
                target,
                lambda: client.get([key], [target.ptr], [nbytes]),
            )
            if not read:
                raise RuntimeError(
                    f"UMBP startup probe: the server at {client.address} did not "
                    f"return the {nbytes}-byte chunk just put"
                )
            _synchronize(pool.device)
            if not torch.equal(source.tensor, target.tensor):
                raise RuntimeError(
                    "UMBP startup probe: the chunk read back differs from the "
                    "one written"
                )
            beacon = None
            if self._store_cfg.lookup_addresses:
                # The PP head asks a server per node, and checks this on the
                # one it asks for this rank's objects (`_ServerLookup`).
                beacon = endpoint_key(namespace, rank)
                [stored] = self._probe_call(
                    pool,
                    leased,
                    source,
                    lambda: client.put([beacon], [source.ptr], [nbytes]),
                    on_raise=self._distrust_store,
                )
                if not stored:
                    raise RuntimeError(
                        f"UMBP startup probe: the server at {client.address} did "
                        f"not store this rank's endpoint beacon {beacon}"
                    )
        except BaseException:
            self._release_once_device_idle(pool, leased)
            raise
        pool.release(leased)
        logger.warning(
            "UMBP startup probe: UMBP cannot remove by key; the probe object %s "
            "stays on the server until it is evicted",
            key,
        )
        if beacon is not None:
            logger.info(
                "UMBP offload: rank %d (node %d) stores to the server at %s; its "
                "endpoint beacon %s is there for the PP head's check",
                rank,
                rank_nodes(self._config, self._world)[rank],
                client.address,
                beacon,
            )

    @staticmethod
    def _probe_call(
        pool: TransferSlotPool,
        leased: list[Slot],
        slot: Slot,
        call: Any,
        *,
        on_raise: Any = None,
    ) -> list[bool]:
        """Run the probe's put or get on ``slot``, quarantining it if it raised.

        A call that returned is settled whatever it answered. A quarantined
        slot leaves ``leased``, the probe's slots still to release, and is
        reported to ``on_raise``, with why, when one is given.
        """
        try:
            return call()
        except CallRefused:
            raise  # nothing was sent: the slot is released with the rest
        except BaseException as exc:
            leased.remove(slot)
            pool.quarantine([slot], reason="a startup probe call raised")
            if on_raise is not None:
                on_raise(f"the startup probe's put raised {exc!r}")
            raise

    # -- transfers -----------------------------------------------------------
    def _put_chunks(
        self,
        client: UMBPStoreClient,
        req: LMCacheReqMeta,
        run: range,
        keys: list[str],
        slots: list[Slot],
    ) -> list[bool]:
        return client.put(
            keys, [slot.ptr for slot in slots], [self._chunk_bytes] * len(slots)
        )

    def _settle_put(
        self, pool: TransferSlotPool, slots: list[Slot], answer: list[bool]
    ) -> str | None:
        # The server copied before it answered: the slots are idle.
        pool.release(slots)
        not_stored = answer.count(False)
        if not_stored:
            return (
                f"the server did not store {not_stored} of {len(answer)} chunks "
                "(UMBP gives no reason: full, or a failed RPC)"
            )
        return None

    def _get_chunks(
        self, client: UMBPStoreClient, keys: list[str], slots: list[Slot]
    ) -> list[bool]:
        return client.get(
            keys, [slot.ptr for slot in slots], [self._chunk_bytes] * len(slots)
        )

    def _get_failure(
        self, pool: TransferSlotPool, slots: list[Slot], answer: list[bool]
    ) -> str | None:
        # A miss, an eviction or an object of another size (another layout)
        # all answer False.
        not_read = answer.count(False)
        if not not_read:
            return None
        pool.release(slots)
        return (
            f"the server did not return {not_read} of {len(answer)} chunks "
            "(UMBP gives no reason: evicted, or a failed RPC)"
        )

    # -- distrust ------------------------------------------------------------
    def _distrust_store(self, why: str) -> None:
        """Load nothing more from the server, and mark it in this process.

        ``why`` is a put that raised: the server may still be copying from the
        quarantined slot into an object, and whether that copy can land in an
        object the server has since given to another key is not something
        UMBP documents. This worker stops loading, for good, and marks the
        server in this process (:mod:`.taint`). The mark is this process's
        only: other worker processes and other engines on the server go on
        loading from it, and a restarted engine does too. A load needs every
        rank's chunks, so every load of this engine fails and its request
        prefills. Saves go on.
        """
        address = self._store_cfg.address
        taint.mark(address, why)
        if self._refuse_loads(why):
            logger.error(
                "UMBP offload: %s, and the server at %s may still be copying it "
                "into an object. This worker loads nothing more from that "
                "server and marks it in this process only; other processes and "
                "engines are not told. Every load of this engine prefills "
                "instead; restart the server, then the engine, to load again",
                why,
                address,
            )

    def _refuse_loads_from_marked_server(self, address: str, why: str) -> str:
        """Load nothing more from a server this process has marked."""
        if self._refuse_loads(why):
            logger.error(
                "UMBP offload: this process marked the server at %s (%s); this "
                "worker loads nothing more from it, and every load of this "
                "engine prefills instead",
                address,
                why,
            )
        return self._store_distrusted or why

    def _load_refusal(self, client: UMBPStoreClient) -> str | None:
        """Why this worker may not load from its server now; None when it may.

        Its own verdict holds for good (`_distrust_store`), and so does this
        process's mark of the server, which another worker of the process may
        have placed a moment ago.
        """
        if self._store_distrusted is not None:
            return self._store_distrusted
        address = self._store_cfg.address
        marked = taint.reason(address)
        if marked is not None:
            return self._refuse_loads_from_marked_server(address, marked)
        return None


__all__ = ["UMBPStoreOffloadConnector"]
