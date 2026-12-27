# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Collective-safe capabilities exposed by an engine and all of its workers.

Callers use this public contract to negotiate optional collective operations
before starting them. Required in-tree engine methods are called directly;
capabilities describe whether every rank can participate in an optional
operation, not whether a Python attribute happens to exist.

Two layers, answering different questions:

- :class:`WorkerCapabilities` -- what one rank can do. Collected from every rank
  over ``collective_rpc``, so discovery uses the mechanism it describes.
- :class:`EngineCapabilities` -- the engine-wide answer: static topology plus the
  **intersection** of the per-rank feature sets.

Intersection, not union, is the load-bearing choice. A feature present on some
ranks cannot be driven by a collective: the ranks that have it would block in
one collective while the rest went elsewhere, which deadlocks the group with no
error. Advertising it would be worse than not knowing.

Kept free of heavy imports for the same reason as ``collective_rpc``: the
dispatch and negotiation layers must import on a machine with no GPU build.
"""

from dataclasses import dataclass, field

# Bump when the collective-RPC wire contract changes incompatibly. A consumer
# that pins a version can refuse to negotiate rather than fail mid-collective.
COLLECTIVE_RPC_PROTOCOL_VERSION = 1

# The weight syncs a runner may be unable to take, as keys of a capability
# report's ``unavailable``: a full-precision reload in place (direct, SHM,
# IPC), a stream over the trainer's RDMA group, and a sync in the
# checkpoint's own format (IPC), written without requantizing.
WEIGHT_RELOAD_FEATURE = "weight_reload"
RDMA_WEIGHT_RECEIVE_FEATURE = "rdma_weight_receive"
CHECKPOINT_FORMAT_WEIGHT_UPDATE_FEATURE = "checkpoint_format_weight_update"
# Releases that free storage. A resident sleep can keep even weights that
# cannot be reloaded.
KV_RELEASE_FEATURE = "kv_release"
WEIGHT_RELEASE_FEATURE = "weight_release"


def pcp_group_size_of(config) -> int:
    """Ranks in AITER's PCP process group, which Ulysses SP runs over too.

    Read with defaults: also called on bare stand-in configs.
    """
    return max(
        int(getattr(config, "prefill_context_parallel_size", 1) or 1),
        int(getattr(config, "sequence_parallel_size", 1) or 1),
    )


def forward_dp_size(config) -> int:
    """DP ranks one forward runs together: 1 under DWDP, whose engines never
    wait on a peer, else every DP rank."""
    if config.enable_dwdp:
        return 1
    return config.parallel_config.data_parallel_size


def dp_lockstep(config) -> bool:
    """Whether the DP engines step together, one collective every step."""
    return forward_dp_size(config) > 1


def peers_share_memory(config) -> bool:
    """Whether every DP engine reads its peers' memory as it runs (DWDP: the
    experts of every layer), so one engine's death stops them all."""
    return config.enable_dwdp


def forward_pulls_peer_weights(config) -> bool:
    """Whether every forward pulls weights from the peers (DWDP), so a forward
    run only to surface output deferred from the last one costs a whole pull."""
    return config.enable_dwdp


def dwdp_prefill(config) -> bool:
    """Whether this engine is a DWDP P/D prefill instance (`kv_producer`), not
    an aggregated one (ATOM_DWDP_AGGREGATED), which also decodes."""
    return config.enable_dwdp and config.pd_kv_role == "kv_producer"


def forward_shares_cus(config) -> bool:
    """Whether the deployment lets kernels on another stream run beside the
    forward: a DWDP P/D prefill instance, which keeps mono, a persistent
    kernel, off (it needs DP = 1). Aggregated DWDP, which also decodes, is not
    validated. It does not vouch for the model (`side_copies_validated`):
    another model's forward may still need every CU co-resident."""
    return dwdp_prefill(config)


def side_copies_validated(config) -> bool:
    """Whether the model declares that its DWDP P/D prefill ran with offload
    copies on side streams: its architecture's check in
    `registry.dwdp_side_copy_checks` passes on this checkpoint's HF config."""
    from atom.models.registry import dwdp_side_copy_checks
    from atom.utils import resolve_obj_by_qualname

    archs = getattr(config.hf_config, "architectures", None) or ()
    paths = [dwdp_side_copy_checks[a] for a in archs if a in dwdp_side_copy_checks]
    if not paths:
        return False
    return bool(resolve_obj_by_qualname(paths[0])(config.hf_config))


@dataclass(frozen=True)
class WorkerCapabilities:
    """One rank's view of itself."""

    protocol_version: int
    tp_rank: int
    dp_rank_local: int
    methods: frozenset[str] = frozenset()
    features: frozenset[str] = frozenset()

    @classmethod
    def from_payload(cls, payload: object) -> "WorkerCapabilities":
        """Build from the dict a worker returned over the wire.

        Tolerant of missing keys on purpose: an older worker that predates a
        field should report less, not fail the whole negotiation.
        """
        if not isinstance(payload, dict):
            raise TypeError(
                f"worker capabilities must be a dict, got {type(payload).__name__}"
            )
        return cls(
            protocol_version=int(payload.get("protocol_version", 0)),
            tp_rank=int(payload.get("tp_rank", -1)),
            dp_rank_local=int(payload.get("dp_rank_local", 0)),
            methods=frozenset(payload.get("methods", ())),
            features=frozenset(payload.get("features", ())),
        )


@dataclass(frozen=True)
class EngineCapabilities:
    """The engine-wide answer a consumer should negotiate against."""

    protocol_version: int
    tp_world_size: int
    data_parallel_size: int
    pipeline_parallel_size: int
    prefill_context_parallel_size: int
    sequence_parallel_size: int
    workers_per_engine: int
    kv_cache_dtype: str
    # Only what every rank reports. See the module docstring.
    methods: frozenset[str] = frozenset()
    features: frozenset[str] = frozenset()
    worker_count: int = 0
    _mismatches: tuple[str, ...] = field(default=())

    @classmethod
    def from_workers(cls, *, config, workers) -> "EngineCapabilities":
        if not workers:
            raise ValueError("no worker capabilities to aggregate")

        versions = {w.protocol_version for w in workers}
        if len(versions) != 1:
            raise RuntimeError(
                f"workers disagree on the RPC protocol version: {sorted(versions)}"
            )

        methods = frozenset.intersection(*(w.methods for w in workers))
        features = frozenset.intersection(*(w.features for w in workers))

        # Record what was dropped, so a caller debugging a "missing" feature can
        # see it was present-but-not-universal rather than absent everywhere.
        union_methods = frozenset.union(*(w.methods for w in workers))
        union_features = frozenset.union(*(w.features for w in workers))
        mismatches = tuple(
            sorted((union_methods - methods) | (union_features - features))
        )

        parallel = getattr(config, "parallel_config", None)
        tp_world_size = int(getattr(config, "tp_world_size", len(workers)))
        pcp_size = int(getattr(config, "prefill_context_parallel_size", 1) or 1)
        sp_size = int(getattr(config, "sequence_parallel_size", 1) or 1)
        return cls(
            protocol_version=versions.pop(),
            tp_world_size=tp_world_size,
            data_parallel_size=int(getattr(parallel, "data_parallel_size", 1) or 1),
            pipeline_parallel_size=int(
                getattr(config, "pipeline_parallel_size", 1) or 1
            ),
            prefill_context_parallel_size=pcp_size,
            sequence_parallel_size=sp_size,
            workers_per_engine=tp_world_size * pcp_group_size_of(config),
            kv_cache_dtype=str(getattr(config, "kv_cache_dtype", "auto")),
            methods=methods,
            features=features,
            worker_count=len(workers),
            _mismatches=mismatches,
        )

    def supports(self, name: str) -> bool:
        """Whether *name* is usable on every rank, as a method or a feature."""
        return name in self.methods or name in self.features

    def partial(self) -> tuple[str, ...]:
        """Names some ranks reported but not all, hence not advertised."""
        return self._mismatches
