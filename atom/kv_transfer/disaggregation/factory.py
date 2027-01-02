# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""
KV Connector Factory — registry-based instantiation.

Enables pluggable KV transfer backends without hard-coding class imports
in the engine.  The default backend (``"moriio"``) is registered at module
load time; additional backends can be added via :meth:`KVConnectorFactory.register`.
"""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Callable, Iterable
from typing import Any, ClassVar

from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.offload import register_backends
from atom.kv_transfer.offload.config import DEFAULT_MIN_LOAD_TOKENS, connector_extras
from atom.kv_transfer.offload.tier import OffloadTierProfile, PoolSharing
from atom.utils import envs

logger = logging.getLogger("atom")

# Used when a non-empty kv_transfer_config omits "kv_connector".
_DEFAULT_BACKEND = "moriio"

# Backends with a remote peer. The rest of the registry is local storage.
PD_TRANSFER_BACKENDS = frozenset({"moriio", "moriio_fabric", "mooncake"})

# An offload tier's roles that both save and load, so the DP ranks load from
# it what another rank saved.
SAVE_AND_LOAD_ROLES = ("offload", "kv_both")


def _leaf_role(sub: Any) -> str:
    return sub.kv_transfer_config.get("kv_role", "offload")


@functools.cache
def _warn_unused_margin(key: str, role: str) -> None:
    logger.warning(
        "%s is ignored with kv_role=%s: sessions move only where a rank both "
        "saves and loads (%s)",
        key,
        role,
        ", ".join(SAVE_AND_LOAD_ROLES),
    )


def resolve_pd_backend(kv_transfer_config: dict | None) -> str | None:
    """Name of the backend that will do P/D transfer, or ``None`` if none will.

    Not the same as ``bool(kv_transfer_config)``: an aggregated node running
    only the LMCache offload tier configures one too. ``multi`` is unwrapped,
    since ``multi[mooncake + lmcache_offload]`` is a mooncake peer.
    """
    sub = pd_transfer_config(kv_transfer_config)
    return None if sub is None else sub.get("kv_connector", _DEFAULT_BACKEND)


def pd_transfer_config(kv_transfer_config: dict | None) -> dict | None:
    """The config of the connector that will do P/D transfer (see
    ``resolve_pd_backend``): ``multi``'s P/D sub-connector, whose own
    ``kv_role`` says the instance's side; ``None`` if none will."""
    cfg = kv_transfer_config or {}
    if not cfg:
        return None

    name = cfg.get("kv_connector", _DEFAULT_BACKEND)
    if name == "multi":
        for sub in cfg.get("connectors", []) or []:
            sub = sub or {}
            if sub.get("kv_connector", _DEFAULT_BACKEND) in PD_TRANSFER_BACKENDS:
                return sub
        return None
    return cfg if name in PD_TRANSFER_BACKENDS else None


def is_pd_consumer(kv_transfer_config: dict | None) -> bool:
    """A P/D decode instance: its P/D connector, `multi`'s sub-connector
    included, is a `kv_consumer`. A load-only offload node, also
    `kv_consumer`, has no P/D connector and is not one."""
    pd = pd_transfer_config(kv_transfer_config)
    return pd is not None and pd.get("kv_role") == "kv_consumer"


def requested_state_transfer_slots(connector: dict) -> int:
    """A connector entry's validated ``state_transfer_slots``, 0 when unset."""
    slots = connector.get("state_transfer_slots", 0)
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 0:
        raise ValueError(
            f"state_transfer_slots must be a non-negative integer, got {slots!r}"
        )
    return slots


def warn_unsized_state_transfer_slots(kv_transfer_config: dict | None, sized: int):
    """Warn when `state_transfer_slots` is set anywhere but sized no slots."""
    cfg = kv_transfer_config or {}
    subs = [cfg, *(sub or {} for sub in cfg.get("connectors") or ())]
    requested = max(requested_state_transfer_slots(sub) for sub in subs)
    if requested and not sized:
        logger.warning(
            "state_transfer_slots=%d is ignored: only a MoRIIO producer that is "
            "the only connector, serving a KDA/GDN model, uses it",
            requested,
        )


class KVConnectorFactory:
    """Registry + factory for KV connector backends.

    Usage::

        # Registration (happens once, typically at import time)
        KVConnectorFactory.register(
            "moriio",
            worker_module="atom.kv_transfer.disaggregation.moriio.moriio_connector",
            worker_class="MoRIIOConnector",
            scheduler_module="atom.kv_transfer.disaggregation.moriio.moriio_connector",
            scheduler_class="MoRIIOConnectorScheduler",
        )

        # Instantiation (called from forward_context.py)
        connector = KVConnectorFactory.create_connector(config, role="worker")
    """

    _registry: ClassVar[dict[str, dict[str, str]]] = {}
    _aliases: ClassVar[dict[str, str]] = {}
    _requires_pd_staging: ClassVar[dict[str, bool]] = {}
    # Whether a backend reads the attention builder's PAGE region map.
    # A bool, or a predicate of the engine config when the answer depends on
    # the model. Absent means yes: a backend that never says otherwise is
    # refused the cache layouts that cannot publish one, rather than handed a
    # `None` its `register_kv_caches` may not survive.
    _reads_block_regions: ClassVar[dict[str, bool | Callable[[Any], bool]]] = {}
    # Whether a region-reading backend copies whole blocks of every published
    # region, so a layer may publish several planes per role (the FP4 indexer's
    # data and e8m0 scale). Absent means no: the P/D backends parse one region
    # per role and layer.
    _copies_whole_block_regions: ClassVar[dict[str, bool]] = {}
    # Whether a region-reading backend places the FP4 sparse indexer's data and
    # e8m0 scale planes (`INDEX_CACHE_ROLE` / `INDEX_SCALE_ROLE` regions) though
    # it does not copy whole blocks. Absent means no.
    _moves_fp4_index_planes: ClassVar[dict[str, bool]] = {}
    # Whether a backend moves NVFP4 KV and index pages (`topology_moves_nvfp4_pages`).
    # Absent means no.
    _moves_nvfp4_pages: ClassVar[dict[str, bool]] = {}
    # Whether a backend moves a DSpark draft's KV kept in a dtype of its own beside an
    # NVFP4 target (`topology_moves_own_dtype_draft`). Absent means no.
    _moves_own_dtype_draft: ClassVar[dict[str, bool]] = {}
    # Whether a backend's MHA PAGE-region path is validated only on the model's
    # admitted layouts (`topology_mha_page_region_restrictors`). Absent means no.
    _restricts_mha_page_regions: ClassVar[dict[str, bool]] = {}
    # Whether an offload tier stores, or a P/D transport moves, a draft window held
    # as per-request state (`topology_keeps_draft_window_state`). Absent means no.
    _keeps_draft_window_state: ClassVar[dict[str, bool]] = {}
    # Whether a backend is a KV offload tier, whose scheduler half rewrites the
    # completion sets it is handed (`process_completions`). Absent means no.
    _offload: ClassVar[dict[str, bool]] = {}
    # Whether a backend stores and restores a PAGE checkpoint image, the
    # per-request state behind a hybrid's pages. Absent means no: a model
    # whose state rides that image refuses it.
    _reads_page_images: ClassVar[dict[str, bool]] = {}
    _min_load_tokens: ClassVar[dict[str, int | None]] = {}
    # Whether a backend's tier is one store every DP rank reads (an LMCache MP
    # server, Mooncake Store, a node's UMBP standalone server), not one per
    # rank. Absent means per rank.
    _shared_tier: ClassVar[dict[str, bool]] = {}
    # Whether a shared tier is shared only by the DP ranks of one node (a
    # node's UMBP standalone server), so a DP group over several nodes cannot
    # count on another rank's puts. Absent means no.
    _node_scoped_tier: ClassVar[dict[str, bool]] = {}
    # Whether an offload tier may run beside a P/D transport in a `multi`
    # (`allows_pd_beside`). Absent means yes.
    _allows_pd_beside: ClassVar[dict[str, bool]] = {}
    # A backend's transfer granularity, read off its connector config alone:
    # "module:function" taking the leaf's `kv_transfer_config`. Absent means 1.
    _chunk_tokens: ClassVar[dict[str, str]] = {}
    _lowers_hbm_hit_to_chunk: ClassVar[dict[str, bool]] = {}
    # A backend whose KV every DP rank can reach (a paged pool shared across
    # ranks, or an offload Store they all load from): "module:function" taking
    # the leaf's `kv_transfer_config`, returning what routing may count on
    # (`pool_sharing`): `copies`, `session_migrate_margin` and `margin_key` as
    # `PoolSharing` has them, or None when it offers nothing for that config.
    _shares_pool: ClassVar[dict[str, str]] = {}
    _classes_for: ClassVar[dict[str, tuple[str, str]]] = {}
    # A backend that stands in for another registered backend under some
    # configurations: "module:function" taking the leaf's `kv_transfer_config`,
    # returning the canonical name of the backend to run (`resolve_backend`).
    _resolvers: ClassVar[dict[str, str]] = {}
    # Backends no configuration names: canonical name -> the backend that
    # resolves to it (`internal_to`).
    _internal: ClassVar[dict[str, str]] = {}
    # Engine-level config validators ("module:function" taking the leaf's
    # `Config`), run before model weights load (`validate_config`).
    _validators: ClassVar[dict[str, str]] = {}

    @classmethod
    def register(
        cls,
        name: str,
        *,
        worker_module: str,
        worker_class: str,
        scheduler_module: str,
        scheduler_class: str,
        aliases: Iterable[str] = (),
        reads_block_regions: bool | Callable[[Any], bool] = True,
        copies_whole_block_regions: bool = False,
        moves_fp4_index_planes: bool = False,
        requires_pd_staging: bool = True,
        offload: bool = False,
        reads_page_images: bool = False,
        min_load_tokens: int | None = None,
        shared_tier: bool = False,
        node_scoped_tier: bool = False,
        allows_pd_beside: bool = True,
        chunk_tokens: str | None = None,
        lowers_hbm_hit_to_chunk: bool = False,
        moves_nvfp4_pages: bool = False,
        moves_own_dtype_draft: bool = False,
        restricts_mha_page_regions: bool = False,
        keeps_draft_window_state: bool = False,
        shares_pool: str | None = None,
        worker_class_for: str | None = None,
        scheduler_class_for: str | None = None,
        resolve_backend: str | None = None,
        internal_to: str | None = None,
        validate_config: str | None = None,
    ) -> None:
        """Register a KV connector backend.

        Args:
            name: Short identifier (e.g. ``"moriio"``).
            worker_module: Fully qualified module path for the worker connector.
            worker_class: Class name within *worker_module*.
            scheduler_module: Fully qualified module path for the scheduler connector.
            scheduler_class: Class name within *scheduler_module*.
            offload: The backend is a KV offload tier; a ``multi`` runs at most
                one (`is_offload_backend`).
            reads_page_images: The backend carries PAGE checkpoint images
                (`reads_page_images`).
            min_load_tokens: This tier's own default for the smallest hit worth
                loading (`resolve_min_load_tokens`); None keeps the global
                default.
            reads_block_regions: Whether this backend reads the PAGE region
                map. A predicate of the engine config is asked when the answer
                depends on the model. The default is True.
            moves_fp4_index_planes: The backend places the FP4 sparse
                indexer's data and e8m0 scale regions, each by its role
                (`topology_region_readers_move_fp4_index`).
            shared_tier: The offload tier is shared by all DP ranks
                (`offload_tier`).
            node_scoped_tier: The shared tier reaches only the DP ranks of one
                node, so `offload_tier` refuses shared-prefix routing when DP
                spans nodes.
            allows_pd_beside: The offload tier may run beside a P/D transport
                in a ``multi`` (`allows_pd_beside`); False refuses that
                topology in `validate_multi_config`.
            chunk_tokens: ``"module:function"`` returning the tier's transfer
                granularity in tokens from the leaf's ``kv_transfer_config``
                (`offload_tier`).
            lowers_hbm_hit_to_chunk: Admission may reload an unaligned HBM tail
                from the preceding transfer chunk, rather than recompute it.
            moves_nvfp4_pages: The backend moves NVFP4 KV and index pages: by the
                head runs their layout declares, or whole.
            moves_own_dtype_draft: The backend moves a DSpark draft's KV in a dtype
                of its own beside an NVFP4 target, its rows as bytes of their own.
            restricts_mha_page_regions: The backend's MHA PAGE-region path is
                validated only on the layouts a model's config admits
                (`topology_mha_page_region_restrictors`).
            keeps_draft_window_state: The offload tier stores, or the P/D
                transport moves, a draft window held as per-request state
                (`topology_keeps_draft_window_state`).
            shares_pool: ``"module:function"`` for a backend whose KV every DP
                rank can reach (a paged pool shared across ranks, or an offload
                Store they all load from), returning from the leaf's
                ``kv_transfer_config`` what routing may count on
                (`pool_sharing`; the keys of `PoolSharing` the leaf decides),
                or None when it offers nothing.
            worker_class_for, scheduler_class_for: ``"module:function"``
                returning the class to build for the engine config, for a
                backend whose classes depend on the model; both or neither.
            resolve_backend: ``"module:function"`` for a backend that runs as
                another registered backend under some configurations. It takes
                the leaf's ``kv_transfer_config`` and returns the canonical
                name to run, this backend's own when it stays itself
                (`resolve_backend`). Every flag, class and validator is then
                read from the backend it resolves to.
            internal_to: Name of the backend that resolves to this one, for a
                backend a configuration never names: it has no alias, so
                `canonical_name` refuses it and points at that backend.
            validate_config: ``"module:function"`` called with each configured
                leaf's engine ``Config`` from ``Config.__post_init__``
                (`validate_config`), refusing unsupported topologies before
                model weights load.
        """
        cls._registry[name] = {
            "worker_module": worker_module,
            "worker_class": worker_class,
            "scheduler_module": scheduler_module,
            "scheduler_class": scheduler_class,
        }
        canonical = name.casefold()
        if internal_to:
            cls._internal[canonical] = internal_to
        else:
            cls._aliases[canonical] = name
        for alias in aliases:
            normalized = alias.strip().casefold()
            if not normalized:
                raise ValueError("KV connector aliases must be non-empty")
            existing = cls._aliases.get(normalized)
            if existing is not None and existing != name:
                raise ValueError(
                    f"KV connector alias {alias!r} is already registered for "
                    f"{existing!r}"
                )
            cls._aliases[normalized] = name
        cls._requires_pd_staging[name] = bool(requires_pd_staging)
        if isinstance(reads_block_regions, bool) or callable(reads_block_regions):
            cls._reads_block_regions[name] = reads_block_regions
        else:
            raise TypeError(
                "reads_block_regions must be a bool or a predicate of the config"
            )
        cls._copies_whole_block_regions[name] = bool(copies_whole_block_regions)
        cls._moves_fp4_index_planes[name] = bool(moves_fp4_index_planes)
        cls._offload[name] = bool(offload)
        cls._reads_page_images[name] = bool(reads_page_images)
        cls._min_load_tokens[name] = min_load_tokens
        cls._shared_tier[name] = bool(shared_tier)
        cls._node_scoped_tier[name] = bool(node_scoped_tier)
        cls._allows_pd_beside[name] = bool(allows_pd_beside)
        cls._lowers_hbm_hit_to_chunk[name] = bool(lowers_hbm_hit_to_chunk)
        cls._moves_nvfp4_pages[name] = bool(moves_nvfp4_pages)
        cls._moves_own_dtype_draft[name] = bool(moves_own_dtype_draft)
        cls._restricts_mha_page_regions[name] = bool(restricts_mha_page_regions)
        cls._keeps_draft_window_state[name] = bool(keeps_draft_window_state)
        if chunk_tokens:
            cls._chunk_tokens[name] = chunk_tokens
        if shares_pool:
            cls._shares_pool[name] = shares_pool
        if (worker_class_for is None) != (scheduler_class_for is None):
            raise ValueError("worker_class_for and scheduler_class_for go together")
        if worker_class_for:
            cls._classes_for[name] = (worker_class_for, scheduler_class_for)
        if resolve_backend:
            cls._resolvers[name] = resolve_backend
        if validate_config:
            cls._validators[name] = validate_config

    @classmethod
    def canonical_name(cls, value: object, *, path: str = "kv_transfer_config") -> str:
        """Resolve a configured connector name through the shared registry.

        Configuration parsing, attention-pool allocation, and connector
        construction must use the same aliases.  Keeping this in the factory
        prevents model backends from inspecting the private registry.
        """

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path} requires a non-empty 'kv_connector' string")
        normalized = value.strip().casefold()
        canonical = cls._aliases.get(normalized)
        if canonical is None:
            owner = cls._internal.get(normalized)
            if owner is not None:
                raise ValueError(
                    f"{path} names {value!r}, which is not a KV connector of "
                    f"its own: it is what {owner!r} runs as under some "
                    f"settings; name {owner!r}"
                )
            available = sorted(
                name for name in cls._registry if name.casefold() not in cls._internal
            )
            raise ValueError(
                f"{path} has unknown KV connector {value!r}; available: {available}"
            )
        return canonical

    @classmethod
    def resolve_backend(cls, name: str, kv_transfer_config: Any) -> str:
        """The backend that runs for canonical ``name`` under this leaf config.

        ``name`` itself unless its registration declares ``resolve_backend``,
        which names the backend to run instead from the config alone.
        """
        target = cls._resolvers.get(name)
        if target is None:
            return name
        module, attr = target.split(":", 1)
        resolved = getattr(importlib.import_module(module), attr)(kv_transfer_config)
        if resolved not in cls._registry:
            raise ValueError(f"KV connector {name!r} resolved to unknown {resolved!r}")
        return resolved

    @classmethod
    def backend_name(
        cls, kv_transfer_config: Any, *, path: str = "kv_transfer_config"
    ) -> str:
        """Canonical name of the backend a leaf's ``kv_transfer_config`` runs,
        after `resolve_backend`; raises when it names none."""
        name = cls.canonical_name(
            (
                kv_transfer_config.get("kv_connector")
                if isinstance(kv_transfer_config, dict)
                else None
            ),
            path=path,
        )
        return cls.resolve_backend(name, kv_transfer_config)

    @classmethod
    def validate_config(cls, config: Any) -> None:
        """Run any registered config validator on each configured leaf backend."""
        kv_cfg = getattr(config, "kv_transfer_config", None)
        if not isinstance(kv_cfg, dict) or not kv_cfg:
            return
        raw = kv_cfg.get("kv_connector", _DEFAULT_BACKEND)
        try:
            cls.canonical_name(raw)
        except ValueError:
            if isinstance(raw, str) and raw.strip().casefold() in cls._internal:
                raise
            return
        for name, leaf_config in cls.leaf_connectors(config) or ():
            target = cls._validators.get(name)
            if target is not None:
                module, attr = target.split(":", 1)
                getattr(importlib.import_module(module), attr)(leaf_config)

    @classmethod
    def pool_sharing(cls, config: Any) -> PoolSharing | None:
        """What a configured backend that shares KV across ranks (a pool, or
        an offload Store) offers DP routing, or None: the answer of the leaf
        that sets a `session_migrate_margin`, else of the first that answers.
        A moved session's history loads from `offload_tier` where that leaf is
        an offload tier (`PoolSharing.tier`), and is copied otherwise. From the
        registry and ``config`` alone; nothing is built.

        Raises:
            ValueError: Two leaves both set a `session_migrate_margin`, or
                `offload_tier` refuses the tier a margin moves sessions over.
        """
        found = cls._pool_sharing_leaf(config)
        if found is None:
            return None
        name, answer = found
        margin = answer.get("session_migrate_margin")
        tier = None
        if margin is not None and cls.is_offload_backend(name):
            tier = cls.offload_tier(config)
        return PoolSharing(
            session_migrate_margin=margin,
            margin_key=answer["margin_key"],
            copies=bool(answer.get("copies")),
            tier=tier,
        )

    @classmethod
    def _pool_sharing_leaf(cls, config: Any) -> tuple[str, dict[str, Any]] | None:
        """The leaf whose `shares_pool` answer routing takes. A hook may
        answer None (a Store with no margin set); an offload tier's answer
        counts only where its role both saves and loads (`_saves_and_loads`),
        a margin set elsewhere being ignored with a warning.

        Raises:
            ValueError: Two leaves both set a `session_migrate_margin`.
        """
        offers = []
        for name, sub in cls.leaf_connectors(config) or ():
            target = cls._shares_pool.get(name)
            if target is None:
                continue
            module, attr = target.split(":", 1)
            sharing = getattr(importlib.import_module(module), attr)(
                sub.kv_transfer_config
            )
            if sharing is None:
                continue
            if cls.is_offload_backend(name) and not cls._saves_and_loads(name, sub):
                if sharing.get("session_migrate_margin") is not None:
                    _warn_unused_margin(sharing["margin_key"], _leaf_role(sub))
                continue
            offers.append((name, sharing))
        moving = [o for o in offers if o[1].get("session_migrate_margin") is not None]
        if len(moving) > 1:
            raise ValueError(
                f"KV connectors {moving[0][0]} and {moving[1][0]} both set "
                "session_migrate_margin; set it on one"
            )
        if moving:
            return moving[0]
        return offers[0] if offers else None

    @classmethod
    def _saves_and_loads(cls, name: str, sub: Any) -> bool:
        """Whether leaf ``name`` is an offload tier whose role both saves and
        loads, so the DP ranks load from it what another rank saved."""
        return cls.is_offload_backend(name) and _leaf_role(sub) in SAVE_AND_LOAD_ROLES

    @classmethod
    def is_offload_backend(cls, name: str) -> bool:
        """Whether the registered backend ``name`` (canonical) is an offload tier."""

        return cls._offload.get(name, False)

    @classmethod
    def reads_page_images(cls, name: str) -> bool:
        """Whether the registered backend ``name`` (canonical) carries PAGE
        checkpoint images."""

        return cls._reads_page_images.get(name, False)

    @classmethod
    def allows_pd_beside(cls, name: str) -> bool:
        """Whether the registered offload backend ``name`` (canonical) may run
        beside a P/D transport in a ``multi``."""

        return cls._allows_pd_beside.get(name, True)

    @classmethod
    def shared_offload_connectors(cls) -> frozenset[str]:
        return frozenset(
            name
            for name in cls._registry
            if cls._offload.get(name, False) and cls._shared_tier.get(name, False)
        )

    @classmethod
    def lowers_hbm_hit_to_chunk(cls, name: str) -> bool:
        return cls._lowers_hbm_hit_to_chunk.get(name, False)

    @classmethod
    def resolve_min_load_tokens(cls, config: Any) -> int:
        """`OFFLOAD_MIN_LOAD_TOKENS` for this configuration: the user's value,
        else the configured offload tier's own default, else
        `DEFAULT_MIN_LOAD_TOKENS`.

        Called once, by `Config`, which keeps it in `offload_min_load_tokens`;
        it is never written into the process environment, so another engine in
        the process keeps its own. A ``multi`` runs at most one offload tier, so
        this reads that leaf, not the P/D transport beside it.
        """
        override = envs.OFFLOAD_MIN_LOAD_TOKENS
        if override is not None:
            return override
        for name, _ in cls.leaf_connectors(config) or ():
            if cls.is_offload_backend(name):
                tier = cls._min_load_tokens.get(name)
                return DEFAULT_MIN_LOAD_TOKENS if tier is None else tier
        return DEFAULT_MIN_LOAD_TOKENS

    @classmethod
    def offload_tier(cls, config: Any) -> OffloadTierProfile:
        """The configured offload tier's `OffloadTierProfile`, from the
        registry and `config` alone (nothing is built)."""
        kv_cfg = getattr(config, "kv_transfer_config", None) or {}
        if not isinstance(kv_cfg, dict):
            return OffloadTierProfile()
        tier = shared = False
        chunk_tokens = 1
        lowers_hbm_hit_to_chunk = False
        loading: set[str] = set()
        for name, sub in cls.leaf_connectors(config) or ():
            if cls._saves_and_loads(name, sub):
                if name == "mooncake_store":
                    from atom.kv_transfer.offload.mooncake_store.config import (
                        parse_mooncake_store_config,
                    )

                    # A worker can read only its NIC's pool. Backend-wide
                    # prefix credit is valid only when all NIC aliases address
                    # the same master/metadata pair. Shared-prefix routing asks
                    # for this profile, and so does `pool_sharing` for a set
                    # mooncake_store.session_migrate_margin with kv_role
                    # offload or kv_both, under any policy. Otherwise per-NIC
                    # pools are kept.
                    extras = connector_extras(sub.kv_transfer_config)
                    if "mooncake_store.pools" in extras:
                        store = parse_mooncake_store_config(sub.kv_transfer_config)
                        if len(store.store_masters()) > 1:
                            raise ValueError(
                                "Shared-prefix DP routing requires one shared "
                                "Mooncake Store pool, and so does a set "
                                "mooncake_store.session_migrate_margin; "
                                "mooncake_store.pools addresses distinct "
                                "master/metadata pairs"
                            )
                if (
                    cls._node_scoped_tier.get(name, False)
                    and config.parallel_config.is_multinode_dp
                ):
                    # Each node's ranks reach only that node's tier: a prefix
                    # held on another node would be credited and miss.
                    raise ValueError(
                        f"Shared-prefix DP routing with {name} is single-node "
                        "only: each node's DP ranks reach only that node's "
                        "tier"
                    )
                tier = True
                loading.add(name)
                shared |= cls._shared_tier.get(name, False)
                lowers_hbm_hit_to_chunk |= cls._lowers_hbm_hit_to_chunk.get(name, False)
                hook = cls._chunk_tokens.get(name)
                if hook:
                    module, _, attr = hook.partition(":")
                    chunk_tokens = getattr(importlib.import_module(module), attr)(
                        sub.kv_transfer_config
                    )
        if not tier:
            return OffloadTierProfile()
        return OffloadTierProfile(
            loads=shared,
            min_load_tokens=config.offload_min_load_tokens,
            load_chunk_tokens=chunk_tokens,
            lowers_hbm_hit_to_chunk=lowers_hbm_hit_to_chunk,
            loading_tiers=frozenset(loading),
        )

    @classmethod
    def connector_name(cls, kv_transfer_config: dict[str, Any] | None) -> str | None:
        """Canonical name of the configured connector; None without a transfer config."""

        if not kv_transfer_config:
            return None
        return cls.resolve_backend(
            cls.canonical_name(kv_transfer_config.get("kv_connector", "moriio")),
            kv_transfer_config,
        )

    @classmethod
    def leaf_connectors(cls, config: Any) -> list[tuple[str, Any]] | None:
        """The transports `config` runs, with `multi` expanded into its subs.

        Each entry is the canonical name and a config whose
        `kv_transfer_config` is that transport's -- the same
        shallow-copy-and-swap `_build_subconnectors` uses to route each entry
        through this factory, so both walks see one sub the same way.

        Empty without a transfer config. None when a `multi` lists no
        connectors or an entry that is not a dict: that is
        `_build_subconnectors`' error to raise, and callers must not read it
        as "no transport".
        """

        kv_cfg = getattr(config, "kv_transfer_config", None) or {}
        name = cls.connector_name(kv_cfg)
        if name is None:
            return []
        if name != "multi":
            return [(name, config)]

        import copy as _copy

        subs = kv_cfg.get("connectors") or ()
        if not subs:
            return None
        leaves = []
        for sub in subs:
            if not isinstance(sub, dict):
                return None
            sub_config = _copy.copy(config)
            sub_config.kv_transfer_config = sub
            sub_leaves = cls.leaf_connectors(sub_config)
            if sub_leaves is None:
                return None
            leaves.extend(sub_leaves)
        return leaves

    @classmethod
    def topology_uses_pd_staging(
        cls,
        kv_transfer_config: dict[str, Any] | None,
        *,
        path: str = "kv_transfer_config",
    ) -> bool:
        """Return whether the configured connector needs compressor P/D staging."""

        if kv_transfer_config is None or kv_transfer_config == {}:
            return False
        if not isinstance(kv_transfer_config, dict):
            raise TypeError(
                "kv_transfer_config must be a dict or None, "
                f"got {type(kv_transfer_config).__name__}"
            )
        connector = cls.backend_name(kv_transfer_config, path=path)
        return cls._requires_pd_staging.get(connector, True)

    @classmethod
    def topology_reads_block_regions(cls, config: Any) -> bool:
        """Does this transport consume the attention backend's PAGE region map?

        Not the same question as `topology_uses_pd_staging`, which answers
        whether a backend needs compressor-only P/D staging. `lmcache_mp`
        declares that False and still builds its cache views straight from
        `KVTransferTensors` -- `_build_cache_views` raises on None -- so a
        caller that needs to know whether the map is read at all cannot reuse
        the staging flag as a proxy for it.

        The verdict comes from `reads_block_regions` on the registration, so a
        new backend declares it where it is written rather than by editing a
        table here, and the default refuses. A backend whose answer depends on
        the model registers a predicate of the config instead of a bool.
        `lmcache_offload`, `mooncake_store` and `umbp_offload` do: only the dense
        codec ignores the regions, and the PAGE layouts (hybrid, m3, kimi_k3,
        V4.1) source their bytes from them. `multi` is whatever it wraps: each
        entry of `connectors` is a full transfer config, and
        `MultiConnector.register_kv_caches` forwards the same tensors to every
        sub, so one region reader settles it.
        """

        leaves = cls.leaf_connectors(config)
        if leaves is None:
            # An empty or unparsable `multi` is `_build_subconnectors`' error
            # to raise, not a reason to declare the map unread.
            return True
        return any(cls._leaf_reads_block_regions(*leaf) for leaf in leaves)

    @classmethod
    def topology_region_readers_copy_whole_blocks(cls, config: Any) -> bool:
        """Is every transport that reads the PAGE region map a whole-block copier?

        Such a transport takes any number of regions per role and layer, so a
        backend may publish extra planes (the FP4 indexer's e8m0 scale)
        without the transport knowing their role; a P/D backend places that
        plane only if it declares `moves_fp4_index_planes`
        (`topology_region_readers_move_fp4_index`). Declared as
        `copies_whole_block_regions` on the registration. False when nothing
        reads the map -- there is no reader to publish to -- or when the
        topology cannot be parsed.
        """

        return cls._every_region_reader_declares(
            config, cls._copies_whole_block_regions
        )

    @classmethod
    def topology_region_readers_move_fp4_index(cls, config: Any) -> bool:
        """Does every transport that reads the PAGE region map carry the FP4
        indexer's two planes: a whole-block copier, or one that declares
        `moves_fp4_index_planes`? False when nothing reads the map or the
        topology cannot be parsed, as `topology_region_readers_copy_whole_blocks`.
        """

        return cls._every_region_reader_declares(
            config, cls._copies_whole_block_regions, cls._moves_fp4_index_planes
        )

    @classmethod
    def _every_region_reader_declares(
        cls, config: Any, *flags: dict[str, bool]
    ) -> bool:
        """Does every transport `config` runs that reads the PAGE region map
        declare one of `flags`? False when none reads it or the topology
        cannot be parsed."""
        leaves = cls.leaf_connectors(config)
        if not leaves:
            return False
        readers = [
            name for name, cfg in leaves if cls._leaf_reads_block_regions(name, cfg)
        ]
        return bool(readers) and all(
            any(flag.get(name, False) for flag in flags) for name in readers
        )

    @classmethod
    def _every_leaf_declares(cls, flags: dict[str, bool], config: Any) -> bool:
        """Does every transport `config` runs declare the flag in `flags`? False when
        it runs none or the topology cannot be parsed."""
        leaves = cls.leaf_connectors(config)
        return bool(leaves) and all(flags.get(name, False) for name, _ in leaves)

    @staticmethod
    def _declaring(flags: dict[str, bool]) -> tuple[str, ...]:
        """The registered backends that declare the flag in `flags`, sorted."""
        return tuple(sorted(name for name, declared in flags.items() if declared))

    @classmethod
    def topology_moves_nvfp4_pages(cls, config: Any) -> bool:
        """Does every transport `config` runs declare `moves_nvfp4_pages`?"""
        return cls._every_leaf_declares(cls._moves_nvfp4_pages, config)

    @classmethod
    def nvfp4_page_connectors(cls) -> tuple[str, ...]:
        """The registered backends that declare `moves_nvfp4_pages`, sorted."""
        return cls._declaring(cls._moves_nvfp4_pages)

    @classmethod
    def topology_moves_own_dtype_draft(cls, config: Any) -> bool:
        """Does every transport `config` runs declare `moves_own_dtype_draft`?"""
        return cls._every_leaf_declares(cls._moves_own_dtype_draft, config)

    @classmethod
    def own_dtype_draft_connectors(cls) -> tuple[str, ...]:
        """The registered backends that declare `moves_own_dtype_draft`, sorted."""
        return cls._declaring(cls._moves_own_dtype_draft)

    @classmethod
    def topology_mha_page_region_restrictors(cls, config: Any) -> tuple[str, ...]:
        """Configured transports declaring `restricts_mha_page_regions`, sorted."""
        leaves = cls.leaf_connectors(config)
        if not leaves:
            return ()
        return tuple(
            sorted(
                {
                    name
                    for name, _ in leaves
                    if cls._restricts_mha_page_regions.get(name, False)
                }
            )
        )

    @classmethod
    def topology_keeps_draft_window_state(cls, config: Any) -> bool:
        """Does every offload tier and P/D transport `config` runs declare
        `keeps_draft_window_state`? True when it runs none; False when the
        topology cannot be parsed."""
        leaves = cls.leaf_connectors(config)
        return leaves is not None and all(
            cls._keeps_draft_window_state.get(name, False)
            for name, _ in leaves
            if cls.is_offload_backend(name) or name in PD_TRANSFER_BACKENDS
        )

    @classmethod
    def draft_window_state_connectors(cls) -> tuple[str, ...]:
        """The registered backends that declare `keeps_draft_window_state`, sorted."""
        return cls._declaring(cls._keeps_draft_window_state)

    @classmethod
    def _leaf_reads_block_regions(cls, connector: str, config: Any) -> bool:
        declared = cls._reads_block_regions.get(connector, True)
        if isinstance(declared, bool):
            return declared
        return bool(declared(config))

    @classmethod
    def kv_budget_reserve_bytes(cls, config: Any) -> int:
        """GPU bytes the configured connectors allocate after the KV cache.

        The model runner sizes the KV cache before any connector exists, so
        each transport's worker class answers from its own config
        (`KVConnectorBase.kv_budget_reserve_bytes`); a `multi` sums its subs.
        """

        total = 0
        # An unparsable `multi` (None) reserves nothing: building it raises
        # before any buffer is allocated.
        for name, leaf_config in cls.leaf_connectors(config) or ():
            klass = cls._worker_class(name, leaf_config)
            total += klass.kv_budget_reserve_bytes(leaf_config)
        return total

    @staticmethod
    def connector_headroom(free: int, connector_bytes: int) -> int:
        """Free GPU bytes left for the KV cache after the connector reserve.

        Free HBM has to cover the buffers the connector allocates after the KV
        cache is sized, or the cache is planned into memory that is not there.
        Pass the group-agreed ``free`` so every rank raises or none does.
        """
        free_for_kv = free - connector_bytes
        if connector_bytes and free_for_kv <= 0:
            raise RuntimeError(
                f"Only {free / (1 << 30):.2f}GB is free on the GPU, less than "
                f"the {connector_bytes / (1 << 30):.2f}GB the KV connector "
                "buffers need after the KV cache is sized; free GPU memory or "
                "turn those buffers off (ATOM_PD_MLA_STAGING=0 / "
                "ATOM_PD_MLA_LANDING=0)."
            )
        return free_for_kv

    @classmethod
    def _worker_class(cls, name: str, config: Any) -> type:
        """The worker connector class backend *name* builds for *config*."""
        entry = cls._registry[name]
        mod = importlib.import_module(entry["worker_module"])
        if name == "mooncake":
            from atom.kv_transfer.disaggregation.mooncake import send_process

            # ATOM_PD_SEND_PROCESS: a producer stage sends from its own process.
            if send_process.send_process_enabled(config):
                return send_process.stage_class()
        if name in cls._classes_for:
            return cls._class_for(cls._classes_for[name][0], config)
        return getattr(mod, entry["worker_class"])

    @classmethod
    def _scheduler_class(cls, name: str, config: Any) -> type:
        """The scheduler connector class backend *name* builds for *config*."""
        if name in cls._classes_for:
            return cls._class_for(cls._classes_for[name][1], config)
        entry = cls._registry[name]
        return getattr(
            importlib.import_module(entry["scheduler_module"]), entry["scheduler_class"]
        )

    @classmethod
    def loads_early(cls, config: Any) -> bool:
        """Whether the configured offload tier loads ahead of `schedule()`: its
        scheduler class's `supports_early_load`, read from the registry and
        `config` alone (nothing is built), so the engine and its workers decide
        it alike before either builds a connector."""
        return any(
            cls.is_offload_backend(name)
            and cls._scheduler_class(name, sub).supports_early_load
            for name, sub in cls.leaf_connectors(config) or ()
        )

    @staticmethod
    def _class_for(target: str, config: Any) -> type:
        module, attr = target.split(":", 1)
        return getattr(importlib.import_module(module), attr)(config)

    @classmethod
    def create_connector(
        cls, config: Any, role: str = "worker"
    ) -> KVConnectorBase | KVConnectorSchedulerBase:
        """Instantiate a connector for the given *role*.

        The backend name is read from
        ``config.kv_transfer_config.get("kv_connector", "moriio")``.

        Args:
            config: Engine configuration object.
            role: ``"worker"`` or ``"scheduler"``.

        Returns:
            A concrete :class:`KVConnectorBase` or
            :class:`KVConnectorSchedulerBase` instance.
        """
        kv_cfg = getattr(config, "kv_transfer_config", {}) or {}
        backend_name = cls.resolve_backend(
            cls.canonical_name(
                kv_cfg.get("kv_connector", _DEFAULT_BACKEND), path="kv_transfer_config"
            ),
            kv_cfg,
        )

        if role == "worker":
            klass = cls._worker_class(backend_name, config)
        elif role == "scheduler":
            klass = cls._scheduler_class(backend_name, config)
        else:
            raise ValueError(f"Unknown role {role!r}, expected 'worker' or 'scheduler'")

        logger.debug(
            "Creating KV connector: backend=%s, role=%s, class=%s",
            backend_name,
            role,
            klass.__name__,
        )
        return klass(config)


# ---------------------------------------------------------------------------
# Built-in backend registration
# ---------------------------------------------------------------------------

KVConnectorFactory.register(
    "moriio",
    worker_module="atom.kv_transfer.disaggregation.moriio.moriio_connector",
    worker_class="MoRIIOConnector",
    scheduler_module="atom.kv_transfer.disaggregation.moriio.moriio_connector",
    scheduler_class="MoRIIOConnectorScheduler",
    # Moves an MHA pool's extra PAGE regions structurally (`_moves_as_regions`);
    # models whose config narrows that path to validated layouts check this flag.
    restricts_mha_page_regions=True,
    # An NVFP4 pool moves as regions, each KV and index page whole. A decode refuses a
    # prefill of another TP size (`_rejects_write_request`), and a prefill a decode of
    # another KV dtype (`_remote_regions`).
    moves_nvfp4_pages=True,
    resolve_backend="atom.kv_transfer.disaggregation.moriio.settings:resolve_backend",
    validate_config=(
        "atom.kv_transfer.disaggregation.moriio.settings:validate_pp_config"
    ),
)

KVConnectorFactory.register(
    "moriio_fabric",
    worker_module="atom.kv_transfer.disaggregation.moriio.fabric_connector",
    worker_class="MoRIIOFabricConnector",
    scheduler_module="atom.kv_transfer.disaggregation.moriio.moriio_connector",
    scheduler_class="MoRIIOConnectorScheduler",
    internal_to="moriio",
    restricts_mha_page_regions=True,
    # No `moves_nvfp4_pages`: its regions move whole as `moriio`'s do, but no GPU has
    # both the fabric and MiniMax-M3's NVFP4 kernels yet, so it has not been run.
    validate_config=(
        "atom.kv_transfer.disaggregation.moriio.settings:validate_fabric_config"
    ),
)

KVConnectorFactory.register(
    "mooncake",
    worker_module="atom.kv_transfer.disaggregation.mooncake.mooncake_connector",
    worker_class="MooncakeConnector",
    scheduler_module="atom.kv_transfer.disaggregation.mooncake.mooncake_connector",
    scheduler_class="MooncakeConnectorScheduler",
    # Cuts an NVFP4 KV page by the head runs `Nvfp4KvLayout.head_runs` declares; the
    # index page has no head axis and moves whole.
    moves_nvfp4_pages=True,
    # Stages the FP4 index data and scale planes onto a DCP shard by role
    # (`STAGED_INDEX_ROLES`), or moves them whole.
    moves_fp4_index_planes=True,
    # A draft's own-dtype rows are units of their own; `pair_units` refuses a
    # consumer whose draft units differ.
    moves_own_dtype_draft=True,
    # Moves a draft window held as per-request state as a slot region.
    keeps_draft_window_state=True,
)

# Composite backend: fans out to several sub-connectors listed under
# kv_transfer_config["connectors"] (e.g. moriio P/D + lmcache_offload on one
# prefill node). Lightweight import — no heavy deps until a sub is built.
KVConnectorFactory.register(
    "multi",
    worker_module="atom.kv_transfer.disaggregation.multi.multi_connector",
    worker_class="MultiConnector",
    scheduler_module="atom.kv_transfer.disaggregation.multi.multi_connector",
    scheduler_class="MultiConnectorScheduler",
)


# Registration is explicit after the factory exists; importing an offload
# value type does not recursively import this factory.
register_backends(KVConnectorFactory)

# Connectors that provide the paged pool itself (atom/kv_transfer/pool).
from atom.kv_transfer.pool import register_backends as _register_pool

_register_pool(KVConnectorFactory)
