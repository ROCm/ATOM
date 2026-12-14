# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Composite KV connector — run several sub-connectors behind one interface.

The canonical use case is a prefill node that must do two things with the same
KV at once:

* **moriio** (``kv_role: kv_producer``) — RDMA-send the KV to a remote decode
  node for P/D disaggregation;
* **lmcache_offload** (``kv_role: offload``) — save the KV to CPU/NVMe so a
  future request that shares the prefix can skip recompute.

A single engine selects exactly one connector (``KVConnectorFactory`` reads one
``kv_connector`` name). ``MultiConnector`` is that one connector; it owns a list
of real sub-connectors and merges their results so the engine, scheduler, and
output aggregator stay unchanged.

Config::

    --kv-transfer-config '{
      "kv_connector": "multi",
      "connectors": [
        {"kv_connector": "moriio", "kv_role": "kv_producer", "proxy_ip": "...", ...},
        {"kv_connector": "lmcache_offload", "kv_role": "offload"}
      ]
    }'

Merge strategy mirrors vLLM's ``MultiConnector``, adapted to ATOM's
``base.py`` interface:

* ``get_num_new_matched_tokens`` — **first-hit-wins**: the first sub-connector
  that reports a prefix match owns the load for that request.
* ``update_state_after_alloc`` / ``request_finished`` — fan out to **all** subs
  (moriio sets up its send, offload sets up its save; both must run).
* ``build_connector_meta`` — returns :class:`MultiConnectorMetadata` carrying one
  sub-metadata per connector, in connector order. The worker de-multiplexes by
  index in ``start_load_kv``.
* ``get_finished`` — union each sub-connector's completion sets independently.
* ``_state_tier`` — the state offload tier, if a sub built one, re-exposed on
  the composite by ``_adopt_state_tier`` at ``register_kv_caches`` time (which
  also refuses two subs that each built one). Mirroring the sub's tier on the
  composite keeps the attribute defined, so a probe for it resolves to the real
  tier instead of raising ``AttributeError``. A config that lists two offload
  subs never gets that far: ``_build_subconnectors`` refuses it before either
  is built.

Completion reporting and source-block retention
----------------------------------------------
Send and save completions are reported immediately so each transfer can make
progress independently. The scheduler retains source blocks through the
sub-connectors' ``should_defer_free`` predicates until pending sends, active
saves, and computed KV awaiting save dispatch have all finished.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any

from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    connector_metadata_has_work,
)

if TYPE_CHECKING:
    from atom.model_engine.kv_block_pool import KVBlockPool, KVPoolMemory

logger = logging.getLogger("atom")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def validate_multi_config(kv_transfer_config: dict) -> list:
    """The sub-connector configs of a ``multi`` transfer config, after refusing
    a topology the composite cannot run. Builds nothing, so `Config` calls it
    before the model loads and `_build_subconnectors` before any sub is built.
    """
    subs = kv_transfer_config.get("connectors")
    if not subs:
        raise ValueError(
            "multi connector requires a non-empty 'connectors' list in "
            "kv_transfer_config"
        )

    offload_subs = []
    written: dict[str, str] = {}
    for i, sub in enumerate(subs):
        if not isinstance(sub, dict) or "kv_connector" not in sub:
            raise ValueError(
                f"connectors[{i}] must be a dict with a 'kv_connector' key, "
                f"got {sub!r}"
            )
        if sub["kv_connector"] == "multi":
            raise ValueError("multi connector cannot nest another 'multi'")
        name = KVConnectorFactory.backend_name(
            sub, path=f"kv_transfer_config.connectors[{i}]"
        )
        if KVConnectorFactory.is_offload_backend(name):
            offload_subs.append(name)
            # Errors name the connector the config wrote, not a backend it
            # resolved to (`umbp_pool` at share_ratio 0).
            written[name] = sub["kv_connector"]
    # Before any sub is built: an offload scheduler's `process_completions`
    # rewrites the completion sets it is handed, and no completion names the
    # sub it belongs to, so two offload subs would retire each other's saves
    # and loads (`MultiConnectorScheduler.process_completions`).
    if len(offload_subs) > 1:
        raise ValueError(
            "multi permits at most one offload sub-connector; got "
            + ", ".join(written[name] for name in offload_subs)
        )
    # A P/D consumer (decode instance) with an offload tier: the scheduler
    # keys its handling of a completed receive on the connector being an
    # offload one, so a received prefill would be resumed as a tier load and
    # its prompt prefilled again, never handed to first decode. No recipe runs
    # this; refuse it rather than recompute every received prompt. A P/D leaf
    # is a consumer unless its role is ``kv_producer``, as it builds itself
    # (``kv_both`` included).
    consumers = [
        sub["kv_connector"]
        for sub in subs
        if not KVConnectorFactory.is_offload_backend(
            KVConnectorFactory.backend_name(sub)
        )
        and sub.get("kv_role", "kv_producer") != "kv_producer"
    ]
    if offload_subs and consumers:
        raise ValueError(
            "multi does not support a P/D consumer with an offload tier ("
            + ", ".join(consumers + [written[name] for name in offload_subs])
            + "): a received prefill would be prefilled again on the decode "
            "instance. Run the decode instance with the P/D connector alone."
        )
    # An offload tier registered with `allows_pd_beside=False`: with the
    # consumer refused above, a P/D transport beside it is a producer
    # (prefill instance).
    solo = [
        name for name in offload_subs if not KVConnectorFactory.allows_pd_beside(name)
    ]
    transports = [
        sub["kv_connector"]
        for sub in subs
        if not KVConnectorFactory.is_offload_backend(
            KVConnectorFactory.backend_name(sub)
        )
    ]
    if solo and transports:
        raise ValueError(
            "multi does not support "
            + ", ".join(written[name] for name in solo)
            + " beside a P/D connector ("
            + ", ".join(transports)
            + "): that offload tier runs on an aggregated instance only."
        )
    return subs


def _build_subconnectors(config: Any, role: str) -> list:
    """Instantiate each sub-connector listed in ``kv_transfer_config.connectors``.

    Each entry is a full ``kv_transfer_config`` dict (with its own
    ``kv_connector`` name). We shallow-copy the engine config, swap in the
    sub-dict, and route through the normal factory — no recursion, since each
    sub names a concrete backend (moriio / lmcache_offload / ...), not ``multi``.
    """
    kvc = getattr(config, "kv_transfer_config", None) or {}
    subs = validate_multi_config(kvc)

    connectors = []
    for i, sub in enumerate(subs):
        cfg_i = copy.copy(config)
        cfg_i.kv_transfer_config = sub
        connectors.append(KVConnectorFactory.create_connector(cfg_i, role=role))
        logger.debug(
            "multi: built sub-connector[%d] backend=%s role=%s",
            i,
            sub["kv_connector"],
            role,
        )
    # Completion reports name a request, not a connector: with two senders the
    # first `finished_sending` would retire both claims and free the source
    # under the other's live RDMA read. Refuse the config rather than grow
    # per-child completion identities for a topology nobody runs. (Two offload
    # subs were refused above, before anything was built.)
    if sum(bool(getattr(c, "is_producer", False)) for c in connectors) > 1:
        raise ValueError(
            "multi permits at most one producer/send sub-connector; got "
            + ", ".join(
                sub["kv_connector"]
                for sub, c in zip(subs, connectors)
                if getattr(c, "is_producer", False)
            )
        )
    return connectors


def _normalize_finished(finished: Any) -> KVConnectorOutput:
    """Coerce a sub-connector's ``get_finished()`` result to KVConnectorOutput.

    Legacy P/D connectors (moriio/mooncake) return a ``(done_sending,
    done_recving)`` tuple; the offload connector already returns a full
    :class:`KVConnectorOutput`.
    """
    if isinstance(finished, KVConnectorOutput):
        return finished
    done_sending, done_recving = finished
    return KVConnectorOutput(
        finished_sending=set(done_sending or ()),
        finished_recving=set(done_recving or ()),
    )


def _first_with(connectors: list, name: str):
    """Return the first sub-connector exposing attribute/method *name*, or None."""
    for c in connectors:
        if hasattr(c, name):
            return c
    return None


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


class MultiConnectorMetadata(ConnectorMetadata):
    """Carries one sub-connector metadata per connector, in connector order.

    Subclasses :class:`ConnectorMetadata` so existing ``isinstance`` checks and
    the worker dispatch path accept it unchanged. The worker reads ``metas`` and
    routes ``metas[i]`` to ``connectors[i].start_load_kv``.
    """

    def __init__(self, metas: list) -> None:
        super().__init__()
        self.metas = list(metas)

    def has_work(self) -> bool:
        """Ask the subs; this wrapper holds none of the work itself.

        Its own base fields are always empty -- everything lives in `metas` --
        so answering from them alone drops every step whose only work belongs
        to a sub. Delegating rather than mirroring the subs' fields is the
        point: the aggregating properties below exist for the idle-dispatch
        path and have to name each field, and `state_loads` was missed there,
        which silently parked every state-only load run under `multi`.
        """
        return super().has_work() or any(
            connector_metadata_has_work(m) for m in self.metas
        )

    @property
    def requests(self):
        """Aggregate of sub-metas' ``requests`` (offload uses this attribute).

        ``EngineCore._dispatch_idle_offload_work`` gates its idle dispatch on a
        truthy ``meta.requests``; exposing it here keeps offload's idle
        save/load flowing when offload runs inside a ``multi`` connector.
        """
        agg: list = []
        for m in self.metas:
            sub = getattr(m, "requests", None)
            if sub:
                agg.extend(sub)
        return agg

    @property
    def lookup_requests_in_step(self):
        """Aggregate of sub-metas' pending lookup-pin releases.

        Same reason as ``requests``: the idle dispatch gates on this, and a
        metadata dropped for looking empty takes the sub-meta's only unpin
        with it.
        """
        agg: list = []
        for m in self.metas:
            sub = getattr(m, "lookup_requests_in_step", None)
            if sub:
                agg.extend(sub)
        return agg


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


class MultiConnector(KVConnectorBase):
    """Worker-side composite connector (one instance per TP rank)."""

    def connect_peers(self, peers) -> int:
        """Every member's `connect_peers` (the P/D one warms its paths)."""
        return sum(
            int(fn(peers))
            for fn in (getattr(c, "connect_peers", None) for c in self._connectors)
            if callable(fn)
        )

    def __init__(self, config: Any) -> None:
        self._connectors = _build_subconnectors(config, role="worker")
        # Producer if any sub is a producer (moriio kv_producer drives the
        # scheduler's producer-side deferred-free path).
        self.is_producer = any(
            getattr(c, "is_producer", False) for c in self._connectors
        )

        # The state tier of whichever sub owns one. Adopted in
        # `register_kv_caches` via `_adopt_state_tier`; set to None here so the
        # attribute exists before the subs register -- a probe for it must
        # resolve, not raise `AttributeError`.
        self._state_tier = None

    def kv_pool_memory(self, config: Any, rank: int) -> KVPoolMemory | None:
        """The pool memory of whichever sub provides the pool (at most one)."""
        provided = [
            memory
            for connector in self._connectors
            if (memory := connector.kv_pool_memory(config, rank)) is not None
        ]
        if len(provided) > 1:
            raise ValueError("at most one sub-connector may provide the KV pool")
        return provided[0] if provided else None

    def register_kv_caches(
        self,
        kv_caches: dict[str, Any],
        transfer_tensors: Any = None,
        num_blocks: int | None = None,
    ) -> None:
        for c in self._connectors:
            c.register_kv_caches(kv_caches, transfer_tensors, num_blocks)
        self._adopt_state_tier()

    def _adopt_state_tier(self) -> None:
        """Take over the one sub-connector's state tier, or refuse two.

        ``_build_subconnectors`` refuses a config that lists two offload
        backends, so two live tiers -- and no answer to "which one packs this
        spill" -- should not reach here; this keeps the guard should a
        non-offload sub ever build a tier. Picking the first is wrong rather
        than arbitrary: a hash could be reported indexed by a tier that never
        stored it, then fetched from one that cannot produce it. Raising at
        model load costs nothing and is loud.
        """
        tiers = [
            c for c in self._connectors if getattr(c, "_state_tier", None) is not None
        ]
        if len(tiers) > 1:
            names = [type(c).__name__ for c in tiers]
            raise ValueError(
                f"multi connector: {len(tiers)} sub-connectors built a state "
                f"offload tier ({names}); exactly one may. List the offload "
                "backend once in kv_transfer_config.connectors."
            )
        self._state_tier = tiers[0]._state_tier if tiers else None

    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        metas = getattr(metadata, "metas", None)
        if metas is None:
            logger.warning(
                "multi: start_load_kv got %s, expected MultiConnectorMetadata",
                type(metadata).__name__,
            )
            return
        for c, m in zip(self._connectors, metas):
            if m is None:
                continue
            c.start_load_kv(m)

    def publish_prefill_chunks(self, batch) -> None:
        for connector in self._connectors:
            connector.publish_prefill_chunks(batch)

    def record_kv_cache_ready(self, req_ids: list) -> None:
        """Forward a prefill-ready event hook to connector implementations."""
        for connector in self._connectors:
            callback = getattr(connector, "record_kv_cache_ready", None)
            if callable(callback):
                callback(req_ids)

    def after_forward(self) -> None:
        """Forward the post-forward hook (lmcache_mp same-step saves)."""
        for connector in self._connectors:
            callback = getattr(connector, "after_forward", None)
            if callable(callback):
                callback()

    def set_forward_stream(self, stream) -> None:
        """Tell every child which stream the forward runs on."""
        for connector in self._connectors:
            connector.set_forward_stream(stream)

    def get_finished(self) -> KVConnectorOutput:
        recv: set = set()
        failed: set = set()
        loaded: set = set()
        load_failed: set = set()
        send_now: list = []
        save_now: list = []
        completions: set = set()
        received_handoffs = {}
        for c in self._connectors:
            o = _normalize_finished(c.get_finished())
            recv |= o.finished_recving
            failed |= o.failed_recving
            loaded |= o.finished_loading
            load_failed |= o.failed_loading
            send_now.extend(o.finished_sending)
            save_now.extend(o.finished_saving)
            completions |= o.connector_completions
            received_handoffs.update(o.received_handoffs)

        return KVConnectorOutput(
            finished_sending=set(send_now),
            finished_saving=set(save_now),
            finished_recving=recv,
            failed_recving=failed,
            finished_loading=loaded,
            failed_loading=load_failed,
            connector_completions=completions,
            received_handoffs=received_handoffs,
        )

    def get_finished_recv_blocks(self) -> list[int]:
        blocks: list[int] = []
        for c in self._connectors:
            blocks.extend(c.get_finished_recv_blocks())
        return blocks

    def close(self) -> None:
        """Tear down every sub-connector at worker teardown.

        `ModelRunner.exit()` resolves `getattr(connector, "close", None)` on the
        composite under `multi`; without this forwarder it returns None and no
        sub is joined -- the offload sub's non-daemon `state-store` /
        `state-load` / `offload-save` threads keep copying out of the KV pool
        that `destroy_dist_env()` is about to release. Guard per sub (`getattr`):
        a producer sub such as moriio need not implement `close`.
        """
        for c in self._connectors:
            fn = getattr(c, "close", None)
            if callable(fn):
                fn()


# ---------------------------------------------------------------------------
# Scheduler side
# ---------------------------------------------------------------------------


def _store_layout(config: Any) -> dict | None:
    """The ``{namespace, world, chunk_tokens}`` of the Mooncake Store this
    server's ``mooncake_store`` sub writes, as the router reads it
    (`offload_report`); None without one, or when it cannot be computed."""
    try:
        from atom.kv_transfer.offload.report import offload_report

        report = offload_report(config)
    except Exception:
        logger.warning("no Mooncake Store layout for the P/D handoff", exc_info=True)
        return None
    if report is None:
        return None
    layout = {k: report[k] for k in ("namespace", "world", "chunk_tokens")}
    logger.info("P/D handoff names the Mooncake Store layout %s", layout)
    return layout


class MultiConnectorScheduler(KVConnectorSchedulerBase):
    """Scheduler-side composite connector."""

    def _prefetch_tier(self):
        # The one offload sub (`validate_multi_config` refuses a second, and a
        # P/D consumer beside it).
        return next((c for c in self._connectors if c.is_offload), None)

    @property
    def chunk_size(self):
        tier = self._prefetch_tier()
        return 0 if tier is None else tier.chunk_size

    @property
    def supports_early_load(self):
        tier = self._prefetch_tier()
        return tier is not None and tier.supports_early_load

    def lookup_ready(self, seq):
        tier = self._prefetch_tier()
        return tier is not None and tier.lookup_ready(seq)

    @property
    def lowers_hbm_hit_to_chunk(self):
        tier = self._prefetch_tier()
        return tier is not None and tier.lowers_hbm_hit_to_chunk

    def hbm_hit_chunk(self, seq):
        tier = self._prefetch_tier()
        return 0 if tier is None else int(tier.hbm_hit_chunk(seq))

    def held_tier_hit(self, seq):
        tier = self._prefetch_tier()
        return 0 if tier is None else int(tier.held_tier_hit(seq))

    def make_block_pool(
        self, config: Any, num_blocks: int, **kwargs: Any
    ) -> KVBlockPool | None:
        """The block pool of whichever sub provides the pool (at most one)."""
        provided = [
            pool
            for connector in self._connectors
            if (pool := connector.make_block_pool(config, num_blocks, **kwargs))
            is not None
        ]
        if len(provided) > 1:
            raise ValueError("at most one sub-connector may provide the KV pool")
        return provided[0] if provided else None

    def bind_block_manager(self, block_manager: Any) -> None:
        """Bind native checkpoint owners before any request can be admitted."""
        for connector in self._connectors:
            bind = getattr(connector, "bind_block_manager", None)
            if callable(bind):
                bind(block_manager)

    def lookup_pending(self, seq: Any) -> bool:
        """True while any sub's external-tier lookup for `seq` is in flight."""
        return any(c.lookup_pending(seq) for c in self._connectors)

    def lookup_would_defer(self, seq: Any) -> bool:
        return any(c.lookup_would_defer(seq) for c in self._connectors)

    def close(self) -> None:
        """Close every sub-connector that holds threads (the offload tier's)."""
        for connector in self._connectors:
            connector.close()

    def cancel_preadmission(self, seq: Any) -> None:
        """Take back an early admission, including each tier's held state."""
        self._load_winner.pop(seq.id, None)
        for connector in self._connectors:
            connector.cancel_preadmission(seq)

    def _sub_methods(self, name: str) -> list:
        """Bound `name` of every sub-connector that implements it."""
        methods = (getattr(c, name, None) for c in self._connectors)
        return [m for m in methods if callable(m)]

    def drop_cached_kv(self) -> bool:
        """Every sub-connector is asked, so each drops what it can."""
        results = [bool(drop()) for drop in self._sub_methods("drop_cached_kv")]
        return all(results)

    def can_detach_lookup(self, seq: Any, num_hbm_tokens: int) -> bool:
        """True only if every sub-connector with a tier lookup can detach it."""
        checks = self._sub_methods("can_detach_lookup")
        return bool(checks) and all(check(seq, num_hbm_tokens) for check in checks)

    def detach_lookup(self, seq: Any, num_hbm_tokens: int) -> bool:
        """Detach the lookup on every sub-connector.

        Called after `can_detach_lookup` agreed, so every sub-connector is
        asked rather than stopping at the first refusal.
        """
        results = [
            bool(detach(seq, num_hbm_tokens))
            for detach in self._sub_methods("detach_lookup")
        ]
        return all(results)

    def prefetch_lookups(self, seqs: Any) -> None:
        """Let each sub send its external-tier lookups ahead of admission."""
        seqs = list(seqs)
        for connector in self._connectors:
            prefetch = getattr(connector, "prefetch_lookups", None)
            if callable(prefetch):
                prefetch(seqs)

    def offer_lookups(self, seqs: Any) -> None:
        """Let each sub start lookups for arrived requests (input IO thread)."""
        seqs = list(seqs)
        for connector in self._connectors:
            offer = getattr(connector, "offer_lookups", None)
            if callable(offer):
                offer(seqs)

    def set_offload_lookups(self, enabled: bool) -> bool:
        """Switch every sub's tier lookups; True if one took it and none refused."""
        results = [
            bool(switch(enabled)) for switch in self._sub_methods("set_offload_lookups")
        ]
        return bool(results) and all(results)

    def note_scheduled_tokens(
        self, scheduled_seqs: Any, num_scheduled_tokens: Any
    ) -> None:
        """Tell each sub how far this step's forward computes each sequence."""
        for connector in self._connectors:
            note = getattr(connector, "note_scheduled_tokens", None)
            if callable(note):
                note(scheduled_seqs, num_scheduled_tokens)

    def __init__(self, config: Any) -> None:
        self._connectors = _build_subconnectors(config, role="scheduler")
        self.is_producer = any(
            getattr(c, "is_producer", False) for c in self._connectors
        )
        # Opt into the scheduler's offload suffix-prefill path if any sub is the
        # offload backend (Scheduler._is_offload_connector reads this).
        self.is_offload = any(c.is_offload for c in self._connectors)
        self.cancels_undispatched_loads = any(
            c.cancels_undispatched_loads for c in self._connectors
        )
        self.enable_chunked_transfer = any(
            getattr(c, "enable_chunked_transfer", False) and c.is_producer
            for c in self._connectors
        )
        # The sub that won `get_num_new_matched_tokens` for each in-flight
        # request, keyed by `seq.id`. The load-side decisions
        # (`should_park_for_load_after_alloc`, the two chunk/partial-prefill
        # siblings, `cancel_undispatched_load` and `pd_receive_block_offset`)
        # belong to whichever sub armed the load, not to whichever sub hosts the
        # state tier -- see `_load_owner` (review round 5, finding 1).
        self._load_winner: dict = {}
        # A P/D producer beside an offload tier: a retiring P keeps serving
        # the sources whose save has not finished (`set_store_saved`).
        self.tracks_store_saves = any(c.is_offload for c in self._connectors) and any(
            getattr(c, "is_producer", False) and not c.is_offload
            for c in self._connectors
        )
        # A P/D producer beside a `mooncake_store` offload names the Store key
        # layout in its handoff, so a decode can resume from P's objects.
        producers = [
            c
            for c in self._connectors
            if getattr(c, "is_producer", False) and hasattr(c, "store_layout")
        ]
        if producers:
            layout = _store_layout(config)
            for connector in producers:
                connector.store_layout = layout

    def _load_owner(self, seq: Any):
        """The sub that armed this request's KV load, or None.

        Recorded at `get_num_new_matched_tokens` time (first-hit-wins, losers
        cancelled). The load-side questions --
        `should_park_for_load_after_alloc`, `adjust_prefill_chunk_after_alloc`,
        `should_park_partial_prefill_for_load` -- ask "is there a load in flight
        for this sequence, and must the forward wait for it?", and
        `cancel_undispatched_load` asks whether that load can be dropped before
        any worker owns it. Those answers are the winner's alone. Routing
        them through `_state_tier_sub()` instead (an earlier fix) named the
        tier sub even when a *different* sub won the load -- e.g. moriio
        winning ahead of `kimi_k3` under `[moriio, kimi_k3]`: the tier sub
        armed nothing, its `_load_specs.get(sid)` was None, so it
        answered "don't park" and the prefill ran over moriio's in-flight KV.
        The tier sub still owns the state-face forwarders; these four
        questions and `pd_receive_block_offset` (which reads `_load_winner`
        directly) follow the load's owner.
        """
        return self._load_winner.get(getattr(seq, "id", None))

    def _state_tier_sub(self):
        """The one sub-connector that actually hosts the state offload tier.

        Selection is by real capability (`has_state_tier`), never by method
        presence: `LMCacheOffloadConnectorScheduler` defines the entire state
        face on every layout, so `_first_with(..., "enqueue_state_stores")`
        would pick a non-tier offload shell -- whose `_impl` has no tier and
        returns False / empty for every state call -- ahead of the shell that
        owns the tier. At most one sub can host the tier: two offload
        sub-connectors are refused at startup (`_build_subconnectors`), so
        "first" here is "only". Returns None when no sub hosts a tier -- the legal
        `[producer]`-only shape -- and the state-face forwarders then fall to
        their no-tier defaults.

        This selects the tier owner for the *state-face* forwarders only
        (`enqueue_state_*`, `take_state_*`, `save_abandon_timeout_s`). The
        load-side questions route through `_load_owner` instead -- the sub that
        armed the load, which need not be the tier owner.
        """
        for c in self._connectors:
            if getattr(c, "has_state_tier", False):
                return c
        return None

    # -- base interface -----------------------------------------------------

    def get_num_new_matched_tokens(self, seq: Any) -> tuple[int, bool]:
        """First-hit-wins, and undo the losers' armed loads.

        A sub's lookup is not side-effect-free: an offload sub arms a KV load
        for any prefix it matches -- it takes an LMCache lookup pin, records a
        `_load_specs` entry and a `_lookup_in_step` id, so `update_state_after_
        alloc` (which the composite fans to *every* sub) later flips
        `can_load=True` and recv-queues that request. Only the first matching
        sub owns the load. If a second sub also matched -- e.g. moriio winning
        ahead of an offload sub -- the loser's armed load fires into the same
        block table on `update_state_after_alloc`: a second writer over the
        winner's KV, plus a `finished_loading` the scheduler never accounted. So
        once a winner is chosen, cancel every other sub's pending load.
        `cancel_pending_load` is idempotent and guarded by `_load_lifecycles`,
        so a sub that armed nothing (a miss, or moriio which has no such method)
        is a no-op.

        Record the winner under `seq.id`: the load-side decisions
        (`should_park_for_load_after_alloc` and siblings) belong to it, not to
        the tier sub (finding 1). Cleared by `request_finished` /
        `cancel_pending_load` / `cancel_undispatched_load`.
        """
        result = (0, False)
        winner = None
        for c in self._connectors:
            toks, needs_load = c.get_num_new_matched_tokens(seq)
            if winner is None and toks > 0:
                result = (toks, needs_load)
                winner = c
        sid = getattr(seq, "id", None)
        if winner is not None:
            self._load_winner[sid] = winner
            for c in self._connectors:
                if c is not winner:
                    c.cancel_pending_load(seq)
        else:
            self._load_winner.pop(sid, None)
        return result

    @property
    def supports_pd_admission(self) -> bool:
        # The PD leg must win remote-prefill lookups before a cache tier can
        # arm another load into the same destination table.
        return (
            bool(self._connectors)
            and self._connectors[0].supports_pd_admission
            and all(c.is_offload for c in self._connectors[1:])
        )

    def supplies_state(self, seq) -> bool:
        return any(c.supplies_state(seq) for c in self._connectors)

    def pd_receive_block_offset(self, seq, num_blocks, num_cached_blocks):
        winner = self._load_winner.get(seq.id)
        if winner is None:
            return None
        return winner.pd_receive_block_offset(seq, num_blocks, num_cached_blocks)

    def cancel_pending_load(self, seq: Any) -> None:
        """Forward a load cancellation to every sub that arms loads.

        The scheduler calls this on `self.kv_connector` -- the composite under
        `multi` -- when a parked load is abandoned (park timeout, request
        finished before its transfer). Only offload subs implement it, and the
        composite had no forwarder, so under `multi` the cancel never reached
        the offload sub: its `_load_specs`/`_reqs_need_recv`/lookup pin leaked
        and the abandoned request stayed recv-queued. Idempotent per sub (the
        `_load_lifecycles` guard), so fanning to all is safe.
        """
        self._load_winner.pop(seq.id, None)
        for c in self._connectors:
            c.cancel_pending_load(seq)

    def cancel_undispatched_load(self, seq: Any) -> bool:
        # Only the winning load owner can prove that no worker has started.
        # An offload loser cannot authorize releasing a P/D owner's blocks.
        owner = self._load_owner(seq)
        if owner is None or not owner.cancel_undispatched_load(seq):
            return False
        self._load_winner.pop(seq.id, None)
        return True

    def build_connector_meta(self) -> MultiConnectorMetadata:
        return MultiConnectorMetadata(
            metas=[c.build_connector_meta() for c in self._connectors]
        )

    def build_load_meta(self) -> MultiConnectorMetadata:
        """The offload tier's queued loads alone (its `build_load_meta`); the
        other subs build with the step's own metadata."""
        tier = self._prefetch_tier()
        return MultiConnectorMetadata(
            metas=[c.build_load_meta() if c is tier else None for c in self._connectors]
        )

    def update_state_after_alloc(self, seq: Any) -> None:
        for c in self._connectors:
            c.update_state_after_alloc(seq)

    def request_finished(self, seq: Any) -> None:
        self._load_winner.pop(seq.id, None)
        for c in self._connectors:
            if hasattr(c, "request_finished"):
                c.request_finished(seq)

    def source_blocks_released(self, seq: Any) -> None:
        # The terminal half of `request_finished` for whichever sub deferred
        # the free. Fanned to all: only the offload sub keeps block-lifetime
        # state, and P/D backends explicitly do nothing.
        for c in self._connectors:
            fn = getattr(c, "source_blocks_released", None)
            if callable(fn):
                fn(seq)

    def waits_for_transfer_report(self, seq: Any) -> bool:
        """True only if every sub still deferring this request waits for reports.

        Clock-based reclaim is skipped only when no deferring sub would act on
        it; a P/D send or an in-process save still gets its abandon path.
        """
        deferring = 0
        for connector in self._connectors:
            should_defer = getattr(connector, "should_defer_free", None)
            if not callable(should_defer) or not should_defer(seq):
                continue
            deferring += 1
            callback = getattr(connector, "waits_for_transfer_report", None)
            if not callable(callback) or callback(seq) is not True:
                return False
        return deferring > 0

    def abandon_save(self, req_id: Any) -> None:
        # Reclamation of a stalled offload save (see
        # `DenseOffloadConnector.abandon_save`). Only the offload sub tracks
        # `_save_inflight`; forward to whichever sub implements it. Idempotent
        # (pop-with-default), so fanning to all is harmless.
        for c in self._connectors:
            fn = getattr(c, "abandon_save", None)
            if callable(fn):
                fn(req_id)

    # -- offload-specific methods, forwarded to the owning sub --------------
    # The scheduler guards every one of these with hasattr(), so MultiConnector
    # only needs to expose them when a sub-connector implements them.

    def should_park_for_load_after_alloc(self, seq: Any) -> bool:
        # Route to the sub that armed this request's load (`_load_owner`), not
        # the tier sub: the question is whether the forward must wait for the
        # in-flight load, and only its owner knows. An offload owner refines via
        # `_decide_load_after_alloc` (kimi_k3's joint-boundary clamp); an owner
        # that armed a load but does not refine (a P/D producer) parks -- the
        # scheduler's own absent-hook default -- so the forward waits rather than
        # running over the load's blocks. No owner means no load: don't park.
        c = self._load_owner(seq)
        if c is not None and hasattr(c, "should_park_for_load_after_alloc"):
            return c.should_park_for_load_after_alloc(seq)
        return c is not None

    def adjust_prefill_chunk_after_alloc(self, seq: Any, chunk: int) -> int:
        # The prefill chunk is sized to the load its owner armed (kimi_k3 clamps
        # it to the joint boundary); a sub that armed nothing must not resize it.
        # Route to the load owner; unchanged if it does not resize.
        c = self._load_owner(seq)
        if c is not None and hasattr(c, "adjust_prefill_chunk_after_alloc"):
            return c.adjust_prefill_chunk_after_alloc(seq, chunk)
        return chunk

    def enqueue_state_loads(self, loads) -> bool:
        """First sub that can carry them owns them; False if none can.

        Only one sub may host the tier (the worker raises at model load when
        two do), so "first" is also "only".

        The False is not a formality: every load here belongs to a parked
        request only a report can wake, and the caller's `hasattr` guard cannot
        catch a swallowed one because this method always exists.

        Select by `has_state_tier`, not method presence -- see
        `_state_tier_sub`.
        """
        c = self._state_tier_sub()
        if c is None:
            return False
        return bool(c.enqueue_state_loads(loads))

    def enqueue_state_stores(self, stores) -> bool:
        """Symmetric to `enqueue_state_loads`: the one sub that hosts the tier
        owns the stores; False if none can.

        Without this forwarder the engine's `getattr(connector,
        "enqueue_state_stores")` misses on the shell, so it takes the "did not
        carry" branch and releases each store's PAGE units *before* the D2H --
        the CPU tier can never fill under `kv_connector: multi`, even with an
        offload sub-connector configured. `_adopt_state_tier` already guarantees
        at most one tier, so "first" is "only" here too.

        Select by `has_state_tier`, not method presence -- see
        `_state_tier_sub`.
        """
        c = self._state_tier_sub()
        if c is None:
            return False
        return bool(c.enqueue_state_stores(stores))

    def enqueue_state_touches(self, hashes) -> bool:
        """State touches to the sub hosting the tier (`_state_tier_sub`);
        False if none does."""
        c = self._state_tier_sub()
        if c is None:
            return False
        return bool(c.enqueue_state_touches(hashes))

    def take_state_touch_verdicts(self) -> dict:
        """`{hash: resident}` from the tier sub; empty if none."""
        c = self._state_tier_sub()
        if c is None:
            return {}
        return c.take_state_touch_verdicts()

    def take_state_reports(self):
        """`(indexed, failed)` from the tier sub, else two empty sets.

        The engine unpacks exactly this 2-tuple (`indexed, failed = take()` in
        `scheduler._update_from_kv_xfer_finished`). Missing here, the engine
        never drains store reports, so pins never settle and stored hashes are
        never indexed -- the CPU tier fills but nothing can be found in it.

        Select by `has_state_tier`, not method presence -- see
        `_state_tier_sub`.
        """
        c = self._state_tier_sub()
        if c is None:
            return set(), set()
        return c.take_state_reports()

    def take_state_load_survived(self) -> set:
        """Requests whose state bytes outlived a failed joint load, from the
        tier sub; empty set if none.

        `Scheduler._update_from_kv_xfer_finished` reads this off the composite,
        and its `getattr(..., None)` default is indistinguishable from "nothing
        survived" -- so without the forwarder every survivor under
        `kv_connector: multi` settled as a failure, forgetting a hash whose
        bytes are present.

        Select by `has_state_tier`, not method presence -- see
        `_state_tier_sub`.
        """
        c = self._state_tier_sub()
        if c is None:
            return set()
        return c.take_state_load_survived()

    def take_state_source_releases(self) -> set:
        """Stores whose PAGE units the GPU has finished reading, from the tier
        sub; empty set if none.

        Its own forwarder rather than a third element of `take_state_reports`,
        for the reason the offload connector records: that tuple's arity is a
        contract with the caller, and widening it once already wedged the pool.

        Select by `has_state_tier`, not method presence -- see
        `_state_tier_sub`.
        """
        c = self._state_tier_sub()
        if c is None:
            return set()
        return c.take_state_source_releases()

    def should_park_partial_prefill_for_load(self, seq: Any) -> bool:
        # Called for every running sequence, so most have no load owner -> False
        # (don't park). Parking a partial prefill to await its load is the
        # load owner's decision; a sub that armed nothing must not answer it.
        c = self._load_owner(seq)
        if c is not None and hasattr(c, "should_park_partial_prefill_for_load"):
            return c.should_park_partial_prefill_for_load(seq)
        return False

    def offload_holds(self, seq: Any) -> bool:
        return any(c.is_offload and c.should_defer_free(seq) for c in self._connectors)

    def store_confirmed(self, seq: Any) -> bool | None:
        """The offload members' answer (all must confirm); None if none can
        tell."""
        answers = [
            fn(seq)
            for c in self._connectors
            if getattr(c, "is_offload", False)
            and callable(fn := getattr(c, "store_confirmed", None))
        ]
        answers = [a for a in answers if a is not None]
        return all(answers) if answers else None

    def source_claims(self, seq: Any) -> bool:
        return any(
            not c.is_offload and c.should_defer_free(seq) for c in self._connectors
        )

    def drop_queued_saves(self, seqs: Any) -> int:
        return sum(int(drop(seqs)) for drop in self._sub_methods("drop_queued_saves"))

    def kv_endpoint(self) -> dict | None:
        """The first member's that has one (the P/D connector's)."""
        for fn in self._sub_methods("kv_endpoint"):
            got = fn()
            if got:
                return got
        return None

    def pending_work_summary(self) -> dict:
        merged: dict = {}
        for summary in self._sub_methods("pending_work_summary"):
            for key, value in summary().items():
                if isinstance(value, (set, frozenset)):
                    merged[key] = frozenset(merged.get(key, ())) | value
                else:
                    merged[key] = merged.get(key, 0) + value
        return merged

    def set_store_saved(self, transfer_ids: Any) -> None:
        for update in self._sub_methods("set_store_saved"):
            update(transfer_ids)

    def should_defer_free(self, seq: Any) -> bool:
        # Defer if ANY sub wants to defer (so neither a pending save nor a
        # pending send loses its blocks early).
        return any(
            hasattr(c, "should_defer_free") and c.should_defer_free(seq)
            for c in self._connectors
        )

    def protected_block_ids(self, seq: Any):
        """Union exact protections only when every deferring sub can narrow."""

        protected: set[int] = set()
        for connector in self._connectors:
            should_defer = getattr(connector, "should_defer_free", None)
            if not callable(should_defer) or not should_defer(seq):
                continue
            callback = getattr(connector, "protected_block_ids", None)
            if not callable(callback):
                return None
            blocks = callback(seq)
            if blocks is None:
                return None
            protected.update(blocks)
        return frozenset(protected)

    def can_partially_deallocate_state(self, seq: Any) -> bool:
        """True only if every sub still deferring this request guarantees it.

        Fail-closed like ``protected_block_ids``: releasing the state slot is
        safe only when no deferring sub still needs the request alive, and a
        missing method is not approval. ``protected_block_ids`` narrows PAGE
        blocks only, so it cannot stand in for a sub's state guarantee.
        """
        deferring = 0
        for connector in self._connectors:
            should_defer = getattr(connector, "should_defer_free", None)
            if not callable(should_defer) or not should_defer(seq):
                continue
            deferring += 1
            callback = getattr(connector, "can_partially_deallocate_state", None)
            if not callable(callback) or callback(seq) is not True:
                return False
        return deferring > 0

    def activate_block_leases(self, seq: Any, block_ids) -> None:
        for connector in self._connectors:
            callback = getattr(connector, "activate_block_leases", None)
            if callable(callback):
                callback(seq, block_ids)

    def take_source_safe_releases(self):
        releases = []
        for connector in self._connectors:
            callback = getattr(connector, "take_source_safe_releases", None)
            if callable(callback):
                releases.extend(callback())
        return releases

    def reclaim_stale_leases(self, timeout_s: float):
        releases = []
        for connector in self._connectors:
            callback = getattr(connector, "reclaim_stale_leases", None)
            if callable(callback):
                releases.extend(callback(timeout_s))
        return releases

    def record_early_release(self, count: int) -> None:
        for connector in self._connectors:
            callback = getattr(connector, "record_early_release", None)
            if callable(callback):
                callback(count)

    def has_pending_work(self) -> bool:
        # A pending send is visible to the engine through the scheduler's
        # deferred_free_blocks; sub-connectors report their offload work here.
        return any(
            c.has_pending_work()
            for c in self._connectors
            if hasattr(c, "has_pending_work")
        )

    def admission_ready(self, seq: Any) -> bool:
        return all(connector.admission_ready(seq) for connector in self._connectors)

    def abort_send(self, seq: Any) -> None:
        for connector in self._connectors:
            connector.abort_send(seq)

    def process_pd_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        for connector in self._connectors:
            output = connector.process_pd_completions(output)
        return output

    def process_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        """Let the one offload sub apply its own completions and normalize output.

        Only offload defines this. Without the fan-out its save/load
        bookkeeping never clears and raw operation ids reach the scheduler,
        which looks requests up by bare id.

        `OffloadSchedulerMixin.process_completions` is *destructive* and cannot
        partition: it replaces `finished_loading`/`failed_loading`/
        `finished_saving` with only the operations it recognises and `.clear()`s
        `connector_completions` wholesale, over the full sets it is handed. Two
        offload subs would each be handed the other's completions -- one sub
        retiring the other's `_save_inflight` (both key by `str(seq.id)`), whose
        `_maybe_release_deferred` then frees blocks the other is still reading,
        plus a WARNING per foreign completion at steady state. There is no shared
        key by which the composite could split the sets per sub.

        That case is now unrepresentable: `_build_subconnectors` refuses two
        offload sub-connectors (every backend registered with `offload=True`)
        before either is built, and only offload subs define
        `process_completions`, so `handlers` is 0 or 1. The direct call is
        byte-for-byte the single-offload (`[producer, offload]`) behaviour.
        `>1` is guarded loudly in case that refusal is ever bypassed --
        silently corrupting saves is the worse failure.
        """
        handlers = [
            handler
            for c in self._connectors
            if callable(handler := getattr(c, "process_completions", None))
        ]
        if not handlers:
            return output
        if len(handlers) > 1:
            raise RuntimeError(
                "multi has >1 offload sub-connector with process_completions; "
                "their completion sets cannot be partitioned per sub and this "
                "composite is refused at startup (_build_subconnectors)."
            )
        return handlers[0](output)

    def save_finished(self, req_id: Any) -> None:
        for c in self._connectors:
            if hasattr(c, "save_finished"):
                c.save_finished(req_id)

    def send_finished(self, req_id: Any) -> None:
        # Offload subs explicitly do nothing; fanning out saves the composite
        # from tracking which index owns the send.
        for c in self._connectors:
            if hasattr(c, "send_finished"):
                c.send_finished(req_id)

    def load_failed(self, req_id: Any) -> None:
        for c in self._connectors:
            if hasattr(c, "load_failed"):
                c.load_failed(req_id)

    def save_abandon_timeout_s(self) -> float:
        """The reclaim window for the offload leg, else 0.0 (disabled).

        `Scheduler._save_abandon_timeout_s` reads this off `self.kv_connector`
        -- the composite under `multi` -- and `getattr`-defaults to 0.0 when it
        is absent. 0.0 silently switches off all three leak reclaimers
        (`_reconcile_stalled_deferred_saves`, `reclaim_stale_state_store_pins`,
        `reconcile_orphan_load_slots`), so a missing forwarder here is not a
        no-op: one lost save report then keeps `has_pending_kv_work()` True
        forever, one dropped store completion pins a checkpoint image out of the
        pool, one orphaned load slot wedges `can_allocate`'s state gate -- with
        no fault to point at. The window is a global LMCache property
        (`LMCACHE_EC_PIN_TIMEOUT_SEC + 30`), identical across offload subs;
        prefer the tier sub, then any offload sub. Select by capability, never
        method presence -- see `_state_tier_sub`.
        """
        c = self._state_tier_sub() or _first_with(
            self._connectors, "save_abandon_timeout_s"
        )
        return c.save_abandon_timeout_s() if c is not None else 0.0

    def release_stalled_save(self, seq: Any) -> None:
        """Forward a stalled-save release to every sub that tracks saves.

        `Scheduler._connector_release_stalled_save` calls this on
        `self.kv_connector` when `_reconcile_stalled_deferred_saves` reclaims a
        save the connector never reported done. Only the offload sub tracks
        `_save_inflight`; fan to whichever subs implement it (idempotent
        pop-with-default, like `abandon_save`), so a producer sub without saves
        is a no-op. Absent here, the connector's stall clock never advances and
        the offload save loop wedges permanently.
        """
        for c in self._connectors:
            fn = getattr(c, "release_stalled_save", None)
            if callable(fn):
                fn(seq)

    def get_statistics(self) -> dict[str, int]:
        """Merge offload metrics across subs, summing shared counters.

        `engine_utility` reads this off `self.kv_connector` under an `hasattr`
        guard and renders `{}` when it is absent -- so under `multi` the whole
        offload metrics block silently reads empty. Sum overlapping int keys
        across every sub that reports (only offload subs do), rather than
        first-hit. At most one offload sub is legal (`_build_subconnectors`), but
        summing stays correct for that one and for any future producer that
        grows int counters.
        """
        merged: dict[str, int] = {}
        for c in self._connectors:
            fn = getattr(c, "get_statistics", None)
            if not callable(fn):
                continue
            for k, v in fn().items():
                merged[k] = merged.get(k, 0) + v
        return merged
