# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Settings of the UMBP offload connector (``umbp_store``).

They come from the connector's ``kv_connector_extra_config`` -- the
top-level transfer config when it has none -- under keys prefixed
``umbp_store.``. The scheduler and every worker parse the same dict, so both
sides agree on the chunk size and on the server they address. No environment
variable is read.

Also what the server holds: the layouts this connector moves (dense, M3
complete PAGEs, and Kimi-K3's MLA rows beside its KDA state tier;
``UMBP_LAYOUTS``) and the key namespace, the store-agnostic one of
:mod:`atom.kv_transfer.offload.kv_store.keys` under UMBP's own prefix, so no
key of this connector is ever a Mooncake Store key.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real
from typing import Any

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.kv_store import keys as store_keys
from atom.kv_transfer.offload.kv_store.layouts import (
    StoreLayouts,
    check_store_engine,
)

logger = logging.getLogger("atom")

KEY_PREFIX = "umbp_store."
_MIB = 1 << 20
#: Kimi-K3: staging MiB a lane takes unless ``state_staging_mib`` says
#: otherwise: the largest K3 PP8 stage image (36.6 MB), rounded up.
STATE_LANE_MIB = 40
#: Kimi-K3: image load threads per stage when neither
#: ``umbp_store.state_load_workers`` nor ``ATOM_UMBP_STATE_LOAD_WORKERS`` sets
#: it: enough that a burst of resumed requests' images is not served one at a
#: time (U40's single lane made each wait 160-450 ms).
DEFAULT_STATE_LOAD_WORKERS = 4
#: Kimi-K3: image store threads per stage. Stores are off the TTFT path.
STATE_STORE_WORKERS = 1
# UMBP's own: no key of this connector is ever a Mooncake Store key.
NAMESPACE_PREFIX = "atomumbp1-"

UMBP_LAYOUTS = StoreLayouts(
    ("dense", "m3", "kimi_k3"),
    refusal=(
        "the UMBP offload moves the dense KV layout, M3 PAGEs, or Kimi-K3's "
        "MLA rows with its KDA state tier"
    ),
)


def store_namespace(config: Any, chunk_tokens: int) -> str:
    """The key prefix every chunk of this engine's KV layout is stored under."""
    return store_keys.store_namespace(
        config,
        chunk_tokens,
        prefix=NAMESPACE_PREFIX,
        codec_id=UMBP_LAYOUTS.codec_id(config),
    )


@dataclass(frozen=True)
class UMBPStoreOffloadConfig:
    """Parsed ``umbp_store.*`` settings."""

    # The standalone server's gRPC address, e.g. ``unix:///tmp/umbp/server.sock``.
    # Started outside ATOM; every worker and the scheduler connect to it.
    address: str
    # How long a client waits for the server to answer when it connects, and
    # how long the startup probe asks again while its put is answered False.
    startup_timeout_ms: int
    # How long a lookup waits for the server; past it every key is absent and
    # the scheduler stops asking for a while. Lookups block the scheduler
    # thread, so 0 (Mori's "wait for ever") is refused.
    lookup_timeout_ms: int
    chunk_tokens: int
    load_pool_mib: int
    save_pool_mib: int
    save_abandon_timeout_s: float
    # ``eager`` (the default): every prompt chunk a prefill computes is put
    # after the prefill, so the server holds a superset of the HBM prefix
    # cache. ``lazy``: a block is put only when HBM is about to evict it
    # (`LazySaveSchedulerMixin`), so the two tiers together hold more prefixes
    # -- the policy for a node whose DRAM is not much larger than its HBM.
    # Lazy needs one chunk per KV block (``chunk_tokens`` = the block size).
    save_policy: str = "eager"
    # Threads that run tier lookups off the scheduler thread: prefetched for
    # the head of the waiting queue (`prefetch_lookups`) and consumed at
    # admission. 0 runs every lookup synchronously on the scheduler thread.
    lookup_threads: int = 1
    # Chunks of the scheduler's own record of what the server holds
    # (`TierIndex`), for ``ATOM_PREFILL_ORDER=cached_first`` ranking only; 0
    # ranks waiting requests by HBM and prefetched lookups alone.
    tier_index_chunks: int = 0
    # Kimi-K3 only: GiB of KDA state images one worker's stage is expected to
    # keep on the server, averaged over the PP stages. Advisory -- UMBP has no
    # per-class quota and ATOM cannot remove an image -- so it only bounds the
    # scheduler's index of stored images (`state_tier_cpu_entries`).
    state_budget_gib: float = 128.0
    # Kimi-K3 only: seconds an image the server confirmed (a store or a touch
    # verdict) is trusted without another touch (`state_tier_verified_for_s`).
    # What it guards against is the server's LRU evicting the image, so it
    # follows how fast the server's DRAM turns over, not how many images the
    # index may name; it used to be derived from `state_budget_gib`, and 32 s
    # is what the default budget gave (128 GiB x 0.25 s/GiB).
    state_verified_for_s: float = 32.0
    # Kimi-K3 only: MiB of the transfer pool's registered memory carved into
    # image-sized staging lanes (`StateStagingPool`), which every state image
    # passes through on its way to and from the server. At least two lanes
    # (one store, one load) must fit the stage's image. None: one lane per
    # image thread (the load threads and the store thread), STATE_LANE_MIB
    # each -- 200 MiB at the default four load threads.
    state_staging_mib: int | None = None
    # Kimi-K3 only: threads per stage that load KDA state images. None:
    # ATOM_UMBP_STATE_LOAD_WORKERS, else DEFAULT_STATE_LOAD_WORKERS.
    state_load_workers: int | None = None
    # Under PP across nodes, where the PP head reaches each node's UMBP
    # standalone server for lookups: one address per node, in node order
    # (node k runs stages k * pp_size_local onwards). Every stage puts and
    # gets through ``address``, its own node's server, so the head asks each
    # node's server for that node's stages' objects. Node 0's entry is
    # normally ``address`` itself; another node's is that server's lookup
    # listener (``host:port``, started with UMBP_STANDALONE_LOOKUP_ADDRESS),
    # which answers lookups only. Only the head asks them. Empty: one node,
    # whose server at ``address`` answers every lookup.
    lookup_addresses: tuple[str, ...] = ()

    def state_staging_bytes(self, lanes: int) -> int:
        """Bytes of image staging: ``state_staging_mib``, else ``lanes``
        lanes of STATE_LANE_MIB."""
        mib = self.state_staging_mib
        return (int(lanes) * STATE_LANE_MIB if mib is None else mib) * _MIB

    @property
    def load_pool_bytes(self) -> int:
        return self.load_pool_mib * _MIB

    @property
    def save_pool_bytes(self) -> int:
        return self.save_pool_mib * _MIB


# The known setting names, after KEY_PREFIX.
_FIELDS = tuple(field.name for field in fields(UMBPStoreOffloadConfig))


def state_load_workers(cfg: UMBPStoreOffloadConfig, env_workers: int | None) -> int:
    """Kimi-K3 image load threads per stage: ``umbp_store.state_load_workers``,
    else ``env_workers`` (``ATOM_UMBP_STATE_LOAD_WORKERS``, read by the
    caller), else `DEFAULT_STATE_LOAD_WORKERS`."""
    if cfg.state_load_workers is not None:
        return int(cfg.state_load_workers)
    return DEFAULT_STATE_LOAD_WORKERS if env_workers is None else int(env_workers)


def kv_load_workers(
    cfg: UMBPStoreOffloadConfig,
    env_load_workers: int | None,
    env_state_workers: int | None,
) -> int:
    """KV load threads per stage: ``env_load_workers`` (``OFFLOAD_LOAD_WORKERS``
    when it is set, read by the caller), else as many as image load threads
    (`state_load_workers`): a Kimi-K3 tier hit is released only once both
    legs land, so neither leg's concurrency should cap the other's."""
    if env_load_workers is not None:
        return int(env_load_workers)
    return state_load_workers(cfg, env_state_workers)


def store_chunk_tokens(kv_transfer_config: Mapping[str, Any] | None) -> int:
    """The transfer granularity shared by routing and the UMBP connector."""
    return offcfg.connector_integer(
        offcfg.connector_extras(kv_transfer_config), f"{KEY_PREFIX}chunk_tokens", 256
    )


def state_budget_gib(kv_transfer_config: Mapping[str, Any] | None) -> float:
    """``umbp_store.state_budget_gib``, read alone: the engine's state index
    asks for it before any connector is built (`state_offload`)."""
    extra = offcfg.connector_extras(kv_transfer_config)
    return _positive_number(
        f"{KEY_PREFIX}state_budget_gib",
        extra.get(f"{KEY_PREFIX}state_budget_gib", 128.0),
    )


def state_verified_for_s(kv_transfer_config: Mapping[str, Any] | None) -> float:
    """``umbp_store.state_verified_for_s``, read alone, like the budget."""
    extra = offcfg.connector_extras(kv_transfer_config)
    return _positive_number(
        f"{KEY_PREFIX}state_verified_for_s",
        extra.get(f"{KEY_PREFIX}state_verified_for_s", 32.0),
    )


def save_policy(kv_transfer_config: Mapping[str, Any] | None) -> str:
    """``umbp_store.save_policy``, read alone (`state_offload`)."""
    extra = offcfg.connector_extras(kv_transfer_config)
    return _save_policy(extra.get(f"{KEY_PREFIX}save_policy", "eager"))


def _positive_number(name: str, value: Any) -> float:
    """A finite number greater than 0."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number")  # noqa: TRY004
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return number


def parse_umbp_store_config(
    kv_transfer_config: Mapping[str, Any] | None,
) -> UMBPStoreOffloadConfig:
    """Parse and validate the ``umbp_store.*`` keys of a transfer config.

    Keys outside that prefix belong to other parts of ATOM and are ignored.

    Raises:
        ValueError: An unknown ``umbp_store.*`` key, a value of the wrong type
            or out of range, or no server address.
    """
    extra = offcfg.connector_extras(kv_transfer_config)
    values: dict[str, Any] = {}
    for key, value in extra.items():
        if not (isinstance(key, str) and key.startswith(KEY_PREFIX)):
            continue
        name = key[len(KEY_PREFIX) :]
        if name not in _FIELDS:
            raise ValueError(
                f"unknown UMBP offload setting {key!r}; known: "
                f"{', '.join(KEY_PREFIX + field for field in _FIELDS)}"
            )
        values[name] = value

    address = values.get("address")
    if address is None:
        raise ValueError(
            f"the UMBP offload needs {KEY_PREFIX}address: the standalone "
            "server's address, e.g. unix:///tmp/umbp/server.sock"
        )
    return UMBPStoreOffloadConfig(
        address=offcfg._strict_text(f"{KEY_PREFIX}address", address),
        startup_timeout_ms=offcfg._strict_integer(
            f"{KEY_PREFIX}startup_timeout_ms",
            values.get("startup_timeout_ms", 10000),
            minimum=1,
        ),
        lookup_timeout_ms=offcfg._strict_integer(
            f"{KEY_PREFIX}lookup_timeout_ms",
            values.get("lookup_timeout_ms", 1000),
            minimum=1,
        ),
        chunk_tokens=offcfg.connector_integer(extra, f"{KEY_PREFIX}chunk_tokens", 256),
        load_pool_mib=offcfg._strict_integer(
            f"{KEY_PREFIX}load_pool_mib", values.get("load_pool_mib", 1024), minimum=1
        ),
        save_pool_mib=offcfg._strict_integer(
            f"{KEY_PREFIX}save_pool_mib", values.get("save_pool_mib", 256), minimum=1
        ),
        save_abandon_timeout_s=offcfg._positive_seconds(
            f"{KEY_PREFIX}save_abandon_timeout_s",
            values.get("save_abandon_timeout_s", 300.0),
        ),
        save_policy=_save_policy(values.get("save_policy", "eager")),
        lookup_threads=offcfg._strict_integer(
            f"{KEY_PREFIX}lookup_threads", values.get("lookup_threads", 1), minimum=0
        ),
        tier_index_chunks=offcfg._strict_integer(
            f"{KEY_PREFIX}tier_index_chunks",
            values.get("tier_index_chunks", 0),
            minimum=0,
        ),
        state_budget_gib=state_budget_gib(kv_transfer_config),
        state_verified_for_s=state_verified_for_s(kv_transfer_config),
        state_staging_mib=_optional_count("state_staging_mib", values),
        state_load_workers=_optional_count("state_load_workers", values),
        lookup_addresses=_lookup_addresses(values.get("lookup_addresses", ())),
    )


def _optional_count(name: str, values: Mapping[str, Any]) -> int | None:
    """``umbp_store.<name>``: a positive integer, or None when not given."""
    value = values.get(name)
    if value is None:
        return None
    return offcfg._strict_integer(f"{KEY_PREFIX}{name}", value, minimum=1)


def _lookup_addresses(value: Any) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        # A settings error, as every other one of `umbp_store.*`.
        raise ValueError(  # noqa: TRY004
            f"{KEY_PREFIX}lookup_addresses must be a list of server addresses, "
            f"one per node, got {value!r}"
        )
    return tuple(
        offcfg._strict_text(f"{KEY_PREFIX}lookup_addresses[{index}]", address)
        for index, address in enumerate(value)
    )


def pp_nodes(config: Any) -> tuple[int, int]:
    """``(nodes, stages per node)`` of the engine's pipeline: one node unless
    it spans several (``--pipeline-parallel-size-local``)."""
    pp = max(1, int(getattr(config, "pipeline_parallel_size", 1) or 1))
    local = int(getattr(config, "pp_size_local", pp) or pp)
    if local < 1 or pp % local:
        return 1, pp  # a slice Config refuses itself (`_check_multinode_pp`)
    return pp // local, local


def rank_nodes(config: Any, world: int) -> list[int]:
    """The node of each store rank (``pp_rank * tp + tp_rank``,
    `pp_aware_rank_and_world`): node k runs stages k * pp_size_local onwards,
    and a stage's TP ranks never span nodes."""
    _, local = pp_nodes(config)
    pp = max(1, int(getattr(config, "pipeline_parallel_size", 1) or 1))
    tp = max(1, int(world) // pp)
    return [(rank // tp) // local for rank in range(int(world))]


def rank_lookup_addresses(
    cfg: UMBPStoreOffloadConfig, config: Any, world: int
) -> list[str]:
    """Per store rank, the server the PP head asks for that rank's objects:
    its node's entry of ``lookup_addresses``, else ``address``.

    Raises:
        ValueError: ``lookup_addresses`` does not name one server per node.
    """
    if not cfg.lookup_addresses:
        return [cfg.address] * int(world)
    nodes, _ = pp_nodes(config)
    if len(cfg.lookup_addresses) != nodes:
        raise ValueError(
            f"{KEY_PREFIX}lookup_addresses names {len(cfg.lookup_addresses)} "
            f"servers, but the pipeline runs on {nodes} node(s): give one per "
            "node, in node order"
        )
    return [cfg.lookup_addresses[node] for node in rank_nodes(config, world)]


def endpoint_key(namespace: str, rank: int) -> str:
    """The object a rank puts on its own node's server at startup when the PP
    head asks several (``lookup_addresses``): the head finds it on the server
    it asks for that rank's objects, under the namespace it computed, or the
    two disagree (`_ServerLookup`'s endpoint check). A fixed key, held across
    restarts: a repeated put of it succeeds."""
    return store_keys.probe_key(namespace, rank, "endpoint")


def _target_host(address: str) -> str:
    """The host of a gRPC ``host:port`` target (``dns:///``, ``ipv4:``
    prefixes and ``[v6]`` brackets allowed)."""
    for scheme in ("dns:///", "dns:", "ipv4:", "ipv6:"):
        if address.startswith(scheme):
            address = address[len(scheme) :]
            break
    if address.startswith("["):
        return address[1:].split("]", 1)[0]
    return address.rsplit(":", 1)[0]


def check_multinode_pp(config: Any, cfg: UMBPStoreOffloadConfig | None = None) -> None:
    """One server per node: under PP across nodes every stage stores its own
    layers on its own node's UMBP standalone server, so the PP head must
    reach every node's server for lookups (``lookup_addresses``).

    ``config`` is the engine config with the UMBP leaf's
    ``kv_transfer_config``; ``cfg`` its parsed settings, parsed here if not
    given. Registered as the backend's check of a pipeline across nodes
    (`KVConnectorFactory.multinode_pp_check`), and run again by
    `check_engine_compatibility`.

    Raises:
        ValueError: ``lookup_addresses`` does not name one server per node,
            or names another node's server by an address the head's node
            cannot reach it by (a Unix socket, loopback).
    """
    if cfg is None:
        cfg = parse_umbp_store_config(getattr(config, "kv_transfer_config", None))
    nodes, local = pp_nodes(config)
    addresses = cfg.lookup_addresses
    if nodes <= 1:
        if len(addresses) > 1:
            raise ValueError(
                f"{KEY_PREFIX}lookup_addresses names {len(addresses)} servers, "
                "but the pipeline runs on one node: name one, or none"
            )
        return
    if len(addresses) != nodes:
        raise ValueError(
            f"the UMBP offload under pipeline parallelism across {nodes} nodes "
            f"needs {KEY_PREFIX}lookup_addresses: one server address per node, "
            "in node order, where the PP head reaches that node's UMBP "
            "standalone server for lookups. Each stage stores its own layers on "
            f"its own node's server, so a head that asks only {cfg.address!r} "
            "misses every chunk of the other nodes' stages. Start each other "
            "node's server with UMBP_STANDALONE_LOOKUP_ADDRESS=<ip>:<port> and "
            f"list that address; got {list(addresses)}"
        )
    stage_ips = list(getattr(config, "pp_stage_ips", None) or ())
    for node, address in enumerate(addresses):
        if node == 0:
            continue  # the head's own node: any address of its server will do
        if address.startswith(("unix:", "/")):
            raise ValueError(
                f"{KEY_PREFIX}lookup_addresses[{node}] = {address!r} is a Unix "
                f"socket: the PP head, on node 0, cannot reach node {node}'s "
                "server by it; give that server's lookup listener (host:port)"
            )
        host = _target_host(address)
        if host in ("localhost", "0.0.0.0", "::1", "") or host.startswith("127."):
            raise ValueError(
                f"{KEY_PREFIX}lookup_addresses[{node}] = {address!r} is not an "
                f"address the PP head, on node 0, reaches node {node} by"
            )
        if len(stage_ips) > node * local and host != stage_ips[node * local]:
            # Maybe on purpose: another NIC of that node.
            logger.warning(
                "UMBP offload: %slookup_addresses[%d] = %r is not on node %d's "
                "--pipeline-parallel-node-ips address %s",
                KEY_PREFIX,
                node,
                address,
                node,
                stage_ips[node * local],
            )


SAVE_POLICIES = ("eager", "lazy")


def _save_policy(value: Any) -> str:
    policy = offcfg._strict_text(f"{KEY_PREFIX}save_policy", value)
    if policy not in SAVE_POLICIES:
        raise ValueError(
            f"{KEY_PREFIX}save_policy must be one of {', '.join(SAVE_POLICIES)}, "
            f"got {policy!r}"
        )
    return policy


def check_engine_compatibility(cfg: UMBPStoreOffloadConfig, config: Any) -> None:
    """Accept dense and M3 PAGE bytes, and Kimi-K3's MLA rows beside its KDA
    state tier; refuse other stateful layouts, DCP, a TP group over several
    nodes, and a pipeline over nodes without a server per node to ask.

    M3 uses complete PAGE regions, including its NSA index cache. Other
    stateful layouts would need a state tier this connector does not host,
    while a DCP rank's pages cover a virtual block that the chunk keys do not
    name. One server serves one node: with TP over several nodes each node's
    ranks would put to their own server while the scheduler asks only its own
    for every rank's keys, so every lookup would miss. A pipeline's stages
    never split a TP group, so across nodes the PP head asks each node's
    server for its own stages' keys (`check_multinode_pp`); Kimi-K3's state
    images stay with the stage that owns them, put and got by that stage's
    worker on its own node's server.

    Raises:
        ValueError: The model uses none of those layouts, DCP > 1, TP spans
            nodes, PP spans nodes without one lookup address per node, the
            chunk is not a whole number of KV blocks, or Kimi-K3 runs without
            what its state tier needs (`_check_kimi_k3`).
    """
    layout = offcfg.select_offload_layout(config)
    UMBP_LAYOUTS.require(layout)
    if config.is_multinode_tp:
        raise ValueError(
            "the UMBP offload serves one node: a tensor-parallel group over "
            "several nodes is not supported (each node's ranks reach only "
            "that node's UMBP standalone server)"
        )
    check_multinode_pp(config, cfg)
    check_store_engine(
        config,
        cfg.chunk_tokens,
        offload="the UMBP offload",
        chunk_setting=f"{KEY_PREFIX}chunk_tokens",
    )
    if cfg.save_policy == "lazy":
        block = int(getattr(config, "kv_cache_block_size", 0) or 0)
        if block and cfg.chunk_tokens != block:
            raise ValueError(
                f"{KEY_PREFIX}save_policy 'lazy' stores one chunk per KV block: "
                f"{KEY_PREFIX}chunk_tokens ({cfg.chunk_tokens}) must equal the "
                f"block size ({block})"
            )
    if layout == "kimi_k3":
        _check_kimi_k3(cfg, config)


def _check_kimi_k3(cfg: UMBPStoreOffloadConfig, config: Any) -> None:
    """Refuse Kimi-K3 where its MLA rows could never be resumed.

    A K3 prefix resumes only where the KDA state at its boundary exists too,
    and the HBM copy of that state dies with its KV. So the rows go to the
    server only beside the state tier, which must both store and load (an
    ``offload`` role); state checkpoints must be on, with the prefix cache
    they are filed in; and a chunk is one KV block, so a joint boundary needs
    no rounding onto the chunk grid and the KV leg moves no chunk past it.
    """
    from atom.model_engine.state_offload import state_tier_capability

    capability = state_tier_capability(config)
    if not (capability.can_store_state and capability.can_load_state):
        raise ValueError(
            "the UMBP offload stores Kimi-K3's MLA rows only beside its KDA "
            "state tier, which this configuration does not host for both "
            f"store and load ({capability.reason or 'the role saves or loads only'})"
        )
    if not getattr(config, "enable_prefix_caching", True):
        raise ValueError(
            "the UMBP offload of Kimi-K3 needs the prefix cache: its state "
            "checkpoints and the rows' boundaries are filed in it"
        )
    if int(getattr(config, "state_checkpoint_interval_tokens", 8192) or 0) == 0:
        raise ValueError(
            "the UMBP offload of Kimi-K3 needs state checkpoints "
            "(--state-checkpoint-interval-tokens 0 turns them off); without "
            "them no stored row is ever resumable"
        )
    block = int(getattr(config, "kv_cache_block_size", 0) or 0)
    if block and cfg.chunk_tokens != block:
        raise ValueError(
            f"the UMBP offload of Kimi-K3 stores one chunk per KV block: "
            f"{KEY_PREFIX}chunk_tokens ({cfg.chunk_tokens}) must equal the "
            f"block size ({block})"
        )


__all__ = [
    "DEFAULT_STATE_LOAD_WORKERS",
    "KEY_PREFIX",
    "SAVE_POLICIES",
    "STATE_LANE_MIB",
    "STATE_STORE_WORKERS",
    "UMBP_LAYOUTS",
    "UMBPStoreOffloadConfig",
    "check_engine_compatibility",
    "check_multinode_pp",
    "endpoint_key",
    "kv_load_workers",
    "parse_umbp_store_config",
    "pp_nodes",
    "rank_lookup_addresses",
    "rank_nodes",
    "state_load_workers",
    "store_namespace",
]
