# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM's in-repo LMCache backend: the `mp.api` protocol over LMCache's
``AtomMPSchedulerAdapter`` / ``AtomMPWorkerAdapter``.

Everything in ``lmcache_mp`` that knows LMCache lives here: the server
address and transport settings, building the adapters and their salted keys,
the transfer spec, converting `StoreLayout` into ``EngineGroupInfo``, probing
what the adapter supports, and the LMCache-version specifics of TP placement.
It is the reference implementation of the protocol, kept in ATOM until LMCache
ships ``lmcache.integration.atom.atom_backend`` (ROCm/ATOM#3231).

TP placement. ATOM hands over uncollapsed ranks and per-group
``tp_replicas`` / ``dcp_shards``. An LMCache whose ``EngineGroupInfo`` carries
those factors counts readers and keys objects from the registration, so they
are passed through. An older LMCache has no such fields: there the backend
folds the replicated ranks itself (world size and worker id divided by
``tp_replicas``, one reader lock per replica on the scheduler's keys), which is
exactly what ATOM did before the protocol existed.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.mp import api
from atom.utils import envs

logger = logging.getLogger("atom")

# Adapter internals the non-blocking lookup drives (its request client and
# result tables). An adapter without them gets blocking lookups.
_ASYNC_ADAPTER_ATTRS = (
    "_client",
    "_parallel",
    "_create_key",
    "_pending_lookups",
    "_lookup_results",
)


def _sole_owner_refcount() -> int:
    """`sys.getrefcount` of an object one attribute alone holds."""
    holder = _Holder(object())
    return sys.getrefcount(holder.value)


@dataclass
class _Holder:
    value: Any


_SOLE_OWNER_REFCOUNT = _sole_owner_refcount()


# -- configuration -------------------------------------------------------------


def _extra(config: api.ConfigView) -> dict[str, Any]:
    return dict(offcfg.connector_extras(dict(config.kv_transfer_config)))


def _configured_chunk_tokens(config: api.ConfigView) -> int:
    """The chunk the connector configuration names (`lmcache.chunk_size`,
    else ``LMCACHE_CHUNK_SIZE``). Objects stored before the protocol existed
    are keyed under a namespace built from it, so the namespace keeps using
    it, and a native layout requires the server to run on it."""
    return offcfg.lmcache_chunk_tokens(dict(config.kv_transfer_config))


def _transfer_mode(config: api.ConfigView) -> str:
    configured_mode = _extra(config).get("lmcache.mp.mp_transfer_mode")
    if configured_mode is None:
        configured_mode = envs.LMCACHE_MP_TRANSFER_MODE
    transfer_mode = str(configured_mode).strip().lower()
    if transfer_mode not in ("auto", "lmcache_driven", "engine_driven"):
        raise ValueError(
            "LMCache MP transfer mode must be 'auto', 'lmcache_driven', or "
            f"'engine_driven', got {configured_mode!r}"
        )
    if transfer_mode == "engine_driven":
        raise NotImplementedError(
            "ATOM lmcache_mp requires LMCache's lmcache_driven transfer path "
            "because engine_driven does not support multiple physical "
            "cache groups"
        )
    return transfer_mode


def _server_urls(config: api.ConfigView) -> list[str]:
    extra = _extra(config)
    configured = extra.get("lmcache.mp.server_urls")
    if configured is not None:
        if isinstance(configured, (list, tuple)):
            urls = [str(value).strip() for value in configured if str(value).strip()]
        else:
            urls = [
                value.strip() for value in str(configured).split(",") if value.strip()
            ]
    else:
        host = str(extra.get("lmcache.mp.host", "tcp://localhost")).strip()
        if not host:
            raise ValueError("lmcache.mp.host must be non-empty")
        port = offcfg._strict_integer(
            "lmcache.mp.port",
            extra.get("lmcache.mp.port", 5555),
            minimum=1,
        )
        if not 1 <= port <= 65535:
            raise ValueError("lmcache.mp.port must be in [1, 65535]")
        urls = [f"{host}:{port}"]
    urls = [url if "://" in url else f"tcp://{url}" for url in urls]
    if len(urls) != 1:
        raise NotImplementedError(
            "lmcache_mp currently supports exactly one LMCache server"
        )
    return urls


def _mq_timeout(config: api.ConfigView) -> float:
    return float(_extra(config).get("lmcache.mp.mq_timeout", 300.0))


def static_caps(config: api.ConfigView) -> api.StaticCaps:
    """What this backend does, from configuration alone; rejects a transfer
    mode it cannot serve."""
    _transfer_mode(config)
    return api.StaticCaps(
        offload=True,
        shared_tier=True,
        copies_whole_block_regions=True,
        native_state=True,
        bounded_replay=True,
        async_lookup=True,
        may_be_resident_grid_safe=True,
    )


# -- LMCache version specifics ---------------------------------------------------


def _engine_group_info_type() -> type:
    try:
        from lmcache.v1.common.group_view import EngineGroupInfo
    except ImportError:
        from lmcache.v1.multiprocess.group_view import EngineGroupInfo
    return EngineGroupInfo


def _type_fields(cls: type) -> tuple[str, ...]:
    struct_fields = getattr(cls, "__struct_fields__", None)
    if struct_fields is not None:
        return tuple(struct_fields)
    if dataclasses.is_dataclass(cls):
        return tuple(f.name for f in dataclasses.fields(cls))
    return ()


def _server_places_tp() -> bool:
    """Whether this LMCache keys objects and counts readers from per-group
    ``tp_replicas`` / ``dcp_shards`` (``EngineGroupInfo`` carries them)."""
    return "tp_replicas" in _type_fields(_engine_group_info_type())


def _lmcache_kv_worker_ids(world_size: int, tp_replicas: int, dcp_shards: int):
    """LMCache's own submitter rule, when this LMCache exposes it."""
    try:
        from lmcache.v1.distributed.api import get_kv_worker_ids
    except ImportError:
        return None
    return list(get_kv_worker_ids(world_size, tp_replicas, dcp_shards))


def _parallel_config(
    parallel: api.ParallelView, tp_replicas: int, *, places_tp: bool
) -> Any:
    from lmcache.integration.atom import AtomMPParallelConfig

    if places_tp:
        return AtomMPParallelConfig(
            world_size=parallel.world_size,
            worker_id=parallel.worker_id,
            tp_size=parallel.tp_size,
        )
    return AtomMPParallelConfig(
        world_size=parallel.world_size * parallel.pp_size // tp_replicas,
        worker_id=parallel.worker_id // tp_replicas,
        tp_size=parallel.tp_size,
    )


# -- adapters ----------------------------------------------------------------------


def _make_scheduler_adapter(ctx: api.SchedulerContext, *, places_tp: bool) -> Any:
    import zmq
    from lmcache.integration.atom import AtomMPSchedulerAdapter

    # An LMCache that places TP counts readers from the registration; an
    # older one needs one read lock per collapsed TP consumer on every key.
    num_kv_readers = None if places_tp else ctx.tp_replicas

    class _SaltedSchedulerAdapter(AtomMPSchedulerAdapter):
        """Salt a session's keys with its prompt's media, and on an older
        LMCache reserve one read lock for every collapsed TP consumer."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # session -> `tier_cache_salt`, for salted prompts only.
            self.cache_salts: dict[str, str] = {}

        def _create_key(self, *args: Any, **kwargs: Any) -> Any:
            key = super()._create_key(*args, **kwargs)
            if num_kv_readers is not None:
                key = replace(key, num_kv_readers=num_kv_readers)
            salt = self.cache_salts.get(key.request_id)
            return replace(key, cache_salt=salt) if salt else key

        def salt_session(self, request_id: str, salt: str) -> None:
            self.cache_salts[request_id] = salt

        def end_session(self, request_id: str) -> None:
            self.cache_salts.pop(request_id, None)
            super().end_session(request_id)

    chunk = _configured_chunk_tokens(ctx.config)
    return _SaltedSchedulerAdapter(
        server_url=_server_urls(ctx.config)[0],
        context=zmq.Context.instance(),
        model_name=ctx.namespace(chunk),
        block_size=ctx.config.block_size,
        parallel_config=_parallel_config(
            ctx.parallel, ctx.tp_replicas, places_tp=places_tp
        ),
        mq_timeout=_mq_timeout(ctx.config),
    )


def _make_worker_adapter(
    ctx: api.WorkerContext, *, tp_replicas: int, places_tp: bool
) -> Any:
    import zmq
    from lmcache.integration.atom import AtomMPWorkerAdapter

    class _SaltedWorkerAdapter(AtomMPWorkerAdapter):
        """Salt a transfer's keys with its prompt's media (`transfer_spec`)."""

        def _create_key(self, request_id: str, spec: Any) -> Any:
            key = super()._create_key(request_id, spec)
            return replace(key, cache_salt=spec.cache_salt)

    extra = _extra(ctx.config)
    chunk = _configured_chunk_tokens(ctx.config)
    return _SaltedWorkerAdapter(
        server_url=_server_urls(ctx.config)[0],
        context=zmq.Context.instance(),
        model_name=ctx.namespace(chunk),
        block_size=ctx.config.block_size,
        parallel_config=_parallel_config(
            ctx.parallel, tp_replicas, places_tp=places_tp
        ),
        mq_timeout=_mq_timeout(ctx.config),
        heartbeat_interval=float(extra.get("lmcache.mp.heartbeat_interval", 10.0)),
        transfer_mode=_transfer_mode(ctx.config),
    )


def transfer_spec(**fields: Any) -> Any:
    """LMCache's `AtomMPTransferSpec` plus the prompt's media
    (``cache_salt``) for the key. Built on first use: LMCache is imported only
    where a transfer is submitted."""
    from lmcache.integration.atom import AtomMPTransferSpec

    return _salted_transfer_spec(AtomMPTransferSpec)(**fields)


@functools.cache
def _salted_transfer_spec(base: type) -> type:
    @dataclass
    class TransferSpec(base):
        cache_salt: str = ""

    return TransferSpec


def _require_native_chunk(config: api.ConfigView, server_chunk: int) -> None:
    """A native layout's namespace is built from the configured chunk, so the
    server must run on the same one."""
    configured_chunk = _configured_chunk_tokens(config)
    if configured_chunk != int(server_chunk):
        raise ValueError(
            "Native-state LMCache configured chunk size must match the MP server: "
            f"configured={configured_chunk}, server={server_chunk}"
        )


def _takes_recorded_events(adapter: Any) -> bool:
    return bool(getattr(type(adapter), "ACCEPTS_RECORDED_PRODUCER_EVENTS", False))


def _records_its_own_events(adapter: Any) -> bool:
    """It would record its pooled event on the submitting thread's stream, not
    behind the forward."""
    return getattr(adapter, "_producer_events", None) is not None and not (
        _takes_recorded_events(adapter)
    )


# -- scheduler side --------------------------------------------------------------


# A ticket's status query that raised; the next poll asks again.
_STATUS_FAILED = object()


class _LookupTicket:
    """One lookup: the ack future, then the prefetch-status future. ``acked``
    asks the backend that sent it, which owns the adapter."""

    __slots__ = ("_ack", "_acked", "_backend", "_status", "fresh", "hit", "session")

    def __init__(
        self,
        backend: LMCacheLookupBackend,
        session: str,
        ack: Any,
        *,
        acked: bool = False,
    ) -> None:
        self.session = session
        self.fresh = True
        self.hit: int | None = None
        self._backend = backend
        self._ack = ack
        self._status: Any = None
        self._acked = acked

    def acked(self) -> bool:
        return self._backend._acked(self)


class LMCacheLookupBackend:
    """`api.LookupBackend` over ``AtomMPSchedulerAdapter``.

    Lookups are non-blocking when the adapter exposes its request client and
    result tables; otherwise they go through its blocking calls and
    ``static_caps.async_lookup`` is False.
    """

    def __init__(self, adapter: Any, caps: api.StaticCaps | None = None) -> None:
        self._adapter = adapter
        self.chunk_tokens = offcfg._strict_integer(
            "LMCache MP chunk size", adapter.lmcache_tokens_per_chunk, minimum=1
        )
        self.hasher: api.ChunkHasher | None = None
        missing = [name for name in _ASYNC_ADAPTER_ATTRS if not hasattr(adapter, name)]
        self._nonblocking = not missing
        if missing:
            logger.warning(
                "LMCache MP adapter %s lacks %s; tier lookups stay synchronous",
                type(adapter).__name__,
                ", ".join(missing),
            )
        caps = caps if caps is not None else api.StaticCaps(async_lookup=True)
        self.static_caps = replace(caps, async_lookup=caps.async_lookup and not missing)
        self._tickets: dict[str, _LookupTicket] = {}
        self._stats = {"lookups": 0, "refused": 0, "requeries": 0, "releases": 0}

    # Exposed for ATOM-side diagnostics and tests; not part of the protocol.
    @property
    def adapter(self) -> Any:
        return self._adapter

    def submit_lookup(
        self,
        session: str,
        token_ids: Sequence[int],
        *,
        hashes: bytes | None = None,
        salt: str = "",
    ) -> _LookupTicket:
        adapter = self._adapter
        if salt:
            adapter.salt_session(session, salt)
        if hashes is not None:
            self._stats["refused"] += 1
            raise api.SubmissionRefused(
                "this LMCache backend takes no caller chunk hashes"
            )
        if not self._nonblocking:
            # The adapter's blocking call keeps its own once-per-session rule.
            adapter.maybe_submit_lookup_request(session, token_ids)
            ticket = _LookupTicket(self, session, None, acked=True)
            self._tickets[session] = ticket
            self._stats["lookups"] += 1
            return ticket
        ticket = self._tickets.get(session)
        if ticket is not None:
            ticket.fresh = False
            return ticket
        if session in adapter._pending_lookups or session in adapter._lookup_results:
            # Already outstanding in the adapter (sent through another
            # path): answer from its table.
            ticket = _LookupTicket(self, session, None, acked=True)
            ticket.fresh = False
            self._tickets[session] = ticket
            return ticket
        aligned_end = (len(token_ids) // self.chunk_tokens) * self.chunk_tokens
        if aligned_end == 0:
            self._stats["refused"] += 1
            raise api.SubmissionRefused("a lookup needs at least one full chunk")
        try:
            key = adapter._create_key(
                token_ids,
                start=0,
                end=aligned_end,
                request_id=session,
                worker_id=None,
            )
        except Exception as exc:
            self._stats["refused"] += 1
            raise api.SubmissionRefused(str(exc)) from exc
        future = adapter._client.lookup(key, adapter._parallel.tp_size)
        ticket = _LookupTicket(self, session, future)
        self._tickets[session] = ticket
        self._stats["lookups"] += 1
        return ticket

    def _acked(self, ticket: _LookupTicket) -> bool:
        if ticket._acked:
            return True
        future = ticket._ack
        try:
            if not future.query():
                return False
            future.result(timeout=0)
        except Exception:
            # Never reached the server: nothing is held, and the session may
            # send a fresh lookup.
            if self._tickets.get(ticket.session) is ticket:
                del self._tickets[ticket.session]
            raise
        adapter = self._adapter
        adapter._pending_lookups.add(ticket.session)
        ticket._status = adapter._client.query_prefetch_status(ticket.session)
        ticket._acked = True
        return True

    def poll_lookup(self, ticket: _LookupTicket) -> int | None:
        if ticket.hit is not None:
            return ticket.hit
        adapter = self._adapter
        if ticket._status is None:
            # Blocking adapter, or a lookup another path left in its table.
            result = adapter.check_lookup_result(ticket.session)
            if result is None:
                return None
            ticket.hit = int(result)
            return ticket.hit
        if ticket._status is _STATUS_FAILED:
            # The last status query failed: ask again.
            self.requery_lookup(ticket)
            return None
        future = ticket._status
        try:
            if not future.query():
                return None
            result = future.result(timeout=0)
        except Exception:
            ticket._status = _STATUS_FAILED
            raise
        if result is None:
            ticket._status = adapter._client.query_prefetch_status(ticket.session)
            return None
        hit = int(result) * self.chunk_tokens
        adapter._lookup_results[ticket.session] = hit
        ticket.hit = hit
        return hit

    def requery_lookup(self, ticket: _LookupTicket) -> None:
        self._stats["requeries"] += 1
        ticket._status = _STATUS_FAILED
        ticket._status = self._adapter._client.query_prefetch_status(ticket.session)

    def release_locks(
        self,
        session: str,
        token_ids: Sequence[int],
        start: int,
        end: int,
        *,
        hashes: bytes | None = None,
    ) -> None:
        if hashes is not None:
            raise api.SubmissionRefused(
                "this LMCache backend takes no caller chunk hashes"
            )
        self._stats["releases"] += 1
        self._adapter.free_lookup_locks(
            token_ids=token_ids, start=start, end=end, request_id=session
        )

    def cleanup(self, session: str) -> None:
        self._tickets.pop(session, None)
        self._adapter.cleanup_lookup_result(session)

    def end_session(self, session: str) -> None:
        self._tickets.pop(session, None)
        self._adapter.end_session(session)

    def stats(self) -> dict[str, Any]:
        return {**self._stats, "outstanding": len(self._tickets)}

    def close(self) -> None:
        shutdown = getattr(self._adapter, "shutdown", None)
        if callable(shutdown):
            shutdown()


def make_lookup(ctx: api.SchedulerContext) -> LMCacheLookupBackend:
    """Connect the scheduler side (handshake: the server's chunk size)."""
    caps = static_caps(ctx.config)
    places_tp = _server_places_tp()
    adapter = _make_scheduler_adapter(ctx, places_tp=places_tp)
    try:
        backend = LMCacheLookupBackend(adapter, caps)
        if ctx.native_state is not None:
            _require_native_chunk(ctx.config, backend.chunk_tokens)
    except Exception:
        shutdown = getattr(adapter, "shutdown", None)
        if callable(shutdown):
            shutdown()
        raise
    return backend


# -- worker side -----------------------------------------------------------------


def engine_group_infos(layout: api.StoreLayout, *, places_tp: bool) -> list[Any]:
    """LMCache's ``EngineGroupInfo`` per kernel group, in order: tensor names
    resolved to their index in ``layout.tensors``. The replication factors
    are passed only to an LMCache that places TP itself."""
    index_of = {name: i for i, name in enumerate(layout.tensors)}
    EngineGroupInfo = _engine_group_info_type()
    infos = []
    for group in layout.groups:
        fields: dict[str, Any] = {
            "engine_group_id": group.engine_group_id,
            "layer_indices": tuple(index_of[name] for name in group.tensor_names),
            "tokens_per_block": group.tokens_per_block,
        }
        if layout.native_state is not None:
            fields.update(
                sw_size_tokens=group.sw_size_tokens,
                recurrent_state=group.recurrent_state,
                extra_object_group_tag=group.extra_object_group_tag,
            )
        if places_tp:
            fields.update(tp_replicas=group.tp_replicas, dcp_shards=group.dcp_shards)
        infos.append(EngineGroupInfo(**fields))
    return infos


def _page_blocks_per_chunk(layout: api.StoreLayout, chunk_tokens: int) -> int:
    """PAGE block ids per chunk: ``chunk_tokens`` over engine group 0's
    ``tokens_per_block``, which every PAGE group must share."""
    page_tokens = {
        group.tokens_per_block for group in layout.groups if group.engine_group_id == 0
    }
    if len(page_tokens) != 1:
        raise ValueError(
            "native PAGE groups must share one tokens_per_block, got "
            f"{sorted(page_tokens)}"
        )
    (tokens_per_block,) = page_tokens
    if chunk_tokens % tokens_per_block:
        raise ValueError(
            f"the {chunk_tokens}-token chunk is not a whole number of "
            f"{tokens_per_block}-token PAGE blocks"
        )
    return chunk_tokens // tokens_per_block


class _LMCacheHandle:
    """`api.TransferHandle` over one LMCache messaging future."""

    __slots__ = ("_future",)

    def __init__(self, future: Any) -> None:
        self._future = future

    @property
    def future(self) -> Any:
        """The LMCache future this handle wraps (diagnostics and tests)."""
        return self._future

    def done(self) -> bool:
        return bool(self._future.query())

    def ok(self) -> bool:
        return self._future.result(timeout=0) is True

    def take_completed_ranges(self) -> list[tuple[int, int]]:
        take = getattr(self._future, "take_completed_ranges", None)
        return [tuple(r) for r in take()] if callable(take) else []

    def releasable(self) -> bool:
        # Never while the server may still use the blocks. LMCache keeps each
        # future until its next submission (or until shutdown drains it);
        # drop it only once this handle is the last holder.
        try:
            if not self.done():
                return False
        except Exception:  # noqa: BLE001  # not provably terminal: keep it
            return False
        return sys.getrefcount(self._future) <= _SOLE_OWNER_REFCOUNT


class _DroppedHandle:
    """A transfer the adapter dropped before submission (server unhealthy):
    terminal and failed, holding nothing."""

    __slots__ = ()

    def done(self) -> bool:
        return True

    def ok(self) -> bool:
        return False

    def take_completed_ranges(self) -> list[tuple[int, int]]:
        return []

    def releasable(self) -> bool:
        return True


class LMCacheTransferBackend:
    """`api.TransferBackend` over ``AtomMPWorkerAdapter``."""

    def __init__(
        self,
        adapter: Any,
        *,
        parallel: api.ParallelView,
        tp_replicas: int = 1,
        dcp_shards: int = 1,
        native_state: api.NativeStateSpec | None = None,
        places_tp: bool = False,
    ) -> None:
        self._adapter = adapter
        self._parallel = parallel
        self._tp_replicas = tp_replicas
        self._dcp_shards = dcp_shards
        self._native_state = native_state
        # PAGE block ids per chunk of a native transfer, from the registered
        # layout (`api.NativeStateSpec.expand_block_ids`).
        self._blocks_per_chunk: int | None = None
        self._places_tp = places_tp
        self.chunk_tokens = offcfg._strict_integer(
            "LMCache MP chunk size", adapter.lmcache_tokens_per_chunk, minimum=1
        )
        self.runtime_caps = api.RuntimeCaps(
            accepts_recorded_fences=_takes_recorded_events(adapter),
            records_own_events=_records_its_own_events(adapter),
            reports_completed_ranges=hasattr(
                adapter, "submit_store_request_with_chunk_events"
            ),
        )
        self._stats = {"saves": 0, "loads": 0, "refused": 0, "dropped": 0}

    @property
    def adapter(self) -> Any:
        return self._adapter

    def register(self, layout: api.StoreLayout) -> None:
        layout.validate(separate_object_groups=self.runtime_caps.separate_object_groups)
        if layout.native_state != self._native_state:
            raise ValueError(
                "the layout's native-state spec differs from the one this "
                "backend connected for"
            )
        world = self._parallel.world_size
        for index, group in enumerate(layout.groups):
            if (group.tp_replicas, group.dcp_shards) != (
                self._tp_replicas,
                self._dcp_shards,
            ):
                raise ValueError(
                    f"kernel group {index} carries (tp_replicas, dcp_shards) = "
                    f"({group.tp_replicas}, {group.dcp_shards}), but this backend "
                    f"connected for ({self._tp_replicas}, {self._dcp_shards})"
                )
            submitters = api.kv_submitters(world, group.tp_replicas, group.dcp_shards)
            if self._places_tp:
                lmcache = _lmcache_kv_worker_ids(
                    world, group.tp_replicas, group.dcp_shards
                )
                if lmcache is not None and list(submitters) != lmcache:
                    raise ValueError(
                        f"kernel group {index}: ATOM's submitters {list(submitters)} "
                        f"differ from LMCache's {lmcache}"
                    )
            elif group.dcp_shards != 1:
                raise NotImplementedError(
                    "this LMCache keys TP-replicated objects without DCP shards"
                )
        blocks_per_chunk = None
        if layout.native_state is not None:
            blocks_per_chunk = _page_blocks_per_chunk(layout, self.chunk_tokens)
        infos = engine_group_infos(layout, places_tp=self._places_tp)
        self._adapter.register_kv_caches(dict(layout.tensors), engine_group_infos=infos)
        self._blocks_per_chunk = blocks_per_chunk

    def _block_ids(self, request: api.TransferRequest) -> list[list[int]]:
        """Per-engine-group block ids. ``ValueError`` for a request that breaks
        the protocol; refused when it carries an image nothing registered."""
        native_state = self._native_state
        if request.state_units and (native_state is None or not native_state.images):
            raise api.SubmissionRefused(
                "a transfer carries a state image, but no image group was registered"
            )
        if native_state is None:
            return [list(request.block_ids)]
        span = request.end - request.start
        if span % self.chunk_tokens:
            raise ValueError(
                f"a native transfer [{request.start}, {request.end}) is not "
                f"aligned to {self.chunk_tokens}-token chunks"
            )
        return native_state.expand_block_ids(
            request.block_ids,
            request.state_units,
            span // self.chunk_tokens,
            blocks_per_chunk=self._blocks_per_chunk,
        )

    def _spec(self, request: api.TransferRequest) -> Any:
        """The adapter's transfer spec; nothing is sent before it returns.

        A request that breaks the protocol raises ``ValueError`` (a caller
        bug); one this backend cannot serve raises ``SubmissionRefused``.
        """
        request.validate(self.chunk_tokens)
        try:
            block_ids = self._block_ids(request)
        except api.SubmissionRefused:
            self._stats["refused"] += 1
            raise
        try:
            if request.hashes is not None:
                raise ValueError("this LMCache backend takes no caller chunk hashes")
            token_ids = request.token_ids
            return transfer_spec(
                token_ids=token_ids if isinstance(token_ids, list) else list(token_ids),
                block_ids=block_ids,
                start=request.start,
                end=request.end,
                cache_salt=request.cache_salt,
            )
        except Exception as exc:
            self._stats["refused"] += 1
            raise api.SubmissionRefused(str(exc)) from exc

    def _kwargs(self, fence_recorded: bool) -> dict[str, Any]:
        if fence_recorded and self.runtime_caps.accepts_recorded_fences:
            return {"producer_event_recorded": True}
        return {}

    @staticmethod
    def _handle(future: Any) -> api.TransferHandle:
        return _DroppedHandle() if future is None else _LMCacheHandle(future)

    def submit_save(
        self,
        session: str,
        request: api.TransferRequest,
        fence: Any,
        *,
        fence_recorded: bool = False,
    ) -> api.TransferHandle:
        spec = self._spec(request)
        adapter = self._adapter
        submit = getattr(
            adapter,
            "submit_store_request_with_chunk_events",
            adapter.submit_store_request,
        )
        future = submit(session, spec, fence, **self._kwargs(fence_recorded))
        self._stats["saves"] += 1
        if future is None:
            self._stats["dropped"] += 1
        return self._handle(future)

    def submit_load(
        self,
        session: str,
        request: api.TransferRequest,
        fence: Any,
        *,
        fence_recorded: bool = False,
    ) -> api.TransferHandle:
        spec = self._spec(request)
        future = self._adapter.submit_retrieve_request(
            session, spec, fence, **self._kwargs(fence_recorded)
        )
        self._stats["loads"] += 1
        if future is None:
            self._stats["dropped"] += 1
        return self._handle(future)

    def stats(self) -> dict[str, Any]:
        return dict(self._stats)

    def close(self) -> None:
        shutdown = getattr(self._adapter, "shutdown", None)
        if callable(shutdown):
            shutdown()


def make_transfer(ctx: api.WorkerContext) -> LMCacheTransferBackend:
    """Connect one worker rank (handshake: chunk size, adapter capabilities)."""
    static_caps(ctx.config)
    places_tp = _server_places_tp()
    tp_replicas, dcp_shards = ctx.tp_replicas, ctx.dcp_shards
    if not places_tp and dcp_shards != 1:
        raise NotImplementedError(
            "this LMCache keys TP-replicated objects without DCP shards"
        )
    adapter = _make_worker_adapter(ctx, tp_replicas=tp_replicas, places_tp=places_tp)
    try:
        backend = LMCacheTransferBackend(
            adapter,
            parallel=ctx.parallel,
            tp_replicas=tp_replicas,
            dcp_shards=dcp_shards,
            native_state=ctx.native_state,
            places_tp=places_tp,
        )
        if ctx.native_state is not None:
            _require_native_chunk(ctx.config, backend.chunk_tokens)
    except Exception:
        shutdown = getattr(adapter, "shutdown", None)
        if callable(shutdown):
            shutdown()
        raise
    return backend


SPEC = api.BackendSpec(
    name="lmcache-inrepo",
    api_versions=((1, 0),),
    static_caps=static_caps,
    make_lookup=make_lookup,
    make_transfer=make_transfer,
)

__all__ = [
    "SPEC",
    "LMCacheLookupBackend",
    "LMCacheTransferBackend",
    "make_lookup",
    "make_transfer",
    "static_caps",
    "transfer_spec",
]
