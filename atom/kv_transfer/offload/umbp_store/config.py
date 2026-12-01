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

KEY_PREFIX = "umbp_store."
_MIB = 1 << 20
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
    # scheduler's index of stored images (`state_tier_cpu_entries`) and how
    # long a confirmed image is trusted without a touch
    # (`state_tier_verified_for_s`).
    state_budget_gib: float = 128.0
    # Kimi-K3 only: MiB of the transfer pool's registered memory carved into
    # image-sized staging lanes (`StateStagingPool`), which every state image
    # passes through on its way to and from the server. At least two lanes
    # (one store, one load) must fit the stage's image: 80 MiB holds two of
    # the largest K3 PP8 image (36.6 MB).
    state_staging_mib: int = 80

    @property
    def state_staging_bytes(self) -> int:
        return self.state_staging_mib * _MIB

    @property
    def load_pool_bytes(self) -> int:
        return self.load_pool_mib * _MIB

    @property
    def save_pool_bytes(self) -> int:
        return self.save_pool_mib * _MIB


# The known setting names, after KEY_PREFIX.
_FIELDS = tuple(field.name for field in fields(UMBPStoreOffloadConfig))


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
        state_staging_mib=offcfg._strict_integer(
            f"{KEY_PREFIX}state_staging_mib",
            values.get("state_staging_mib", 80),
            minimum=1,
        ),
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
    state tier; refuse other stateful layouts, DCP and a TP group over several
    nodes.

    M3 uses complete PAGE regions, including its NSA index cache. Other
    stateful layouts would need a state tier this connector does not host,
    while a DCP rank's pages cover a virtual block that the chunk keys do not
    name. One server serves one node: with TP over several nodes each node's
    ranks would put to their own server while the scheduler asks only its own
    for every rank's keys, so every lookup would miss.

    Raises:
        ValueError: The model uses none of those layouts, DCP > 1, TP spans
            nodes, the chunk is not a whole number of KV blocks, or Kimi-K3
            runs without what its state tier needs (`_check_kimi_k3`).
    """
    layout = offcfg.select_offload_layout(config)
    UMBP_LAYOUTS.require(layout)
    if config.is_multinode_tp:
        raise ValueError(
            "the UMBP offload serves one node: a tensor-parallel group over "
            "several nodes is not supported (each node's ranks reach only "
            "that node's UMBP standalone server)"
        )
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
    "KEY_PREFIX",
    "SAVE_POLICIES",
    "UMBP_LAYOUTS",
    "UMBPStoreOffloadConfig",
    "check_engine_compatibility",
    "parse_umbp_store_config",
    "store_namespace",
]
