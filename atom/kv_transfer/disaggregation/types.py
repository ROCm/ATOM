# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""
Shared type definitions for the KV cache disaggregation subsystem.

This module is the single source of truth for data structures exchanged
between the scheduler, engine core, worker-side connectors, and the
KV output aggregator.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import Any

from atom.kv_transfer.disaggregation.chunked_prefill import PrefillHandoff

logger = logging.getLogger("atom")

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

EngineId = str
ReqId = str | int
TransferId = str | int


def answered_transfer_id(transfer_id: TransferId, server_id: str) -> str:
    """The id a P/D producer's answer names a source by: ``transfer_id`` and the
    producer's `server_instance_id`. Request ids start over with the producer and a
    consumer can outlive it, so the first alone could name another request's KV. The
    consumer sends the id back unchanged."""
    return f"{transfer_id}@{server_id}"


def read_transfer_id(answered_id: Any) -> tuple[TransferId, str]:
    """The two parts of an `answered_transfer_id`; the second is empty for a
    producer of an older version, which answered with the first alone."""
    transfer_id, found, server_id = str(answered_id).rpartition("@")
    if not found:
        transfer_id, server_id = server_id, ""
    return int(transfer_id) if transfer_id.isdecimal() else transfer_id, server_id


def kv_config_has_producer(kv_config: object) -> bool:
    """Whether a KV config contains a P/D producer, including ``multi``.

    Both the scheduler and the model runner branch on this: a producer
    prefills and hands the request off after one token, so it never
    speculates. It still defers output unless PP > 1, `--enable-dwdp` is on,
    or its attention keeps recurrent state (`defers_output`;
    `ATOM_PD_PRODUCER_DEFER_OUTPUT=1` defers that last one too): a deferred handoff request (`max_tokens` 1) is held while
    its T0 is in flight and is not decoded on P
    (`Scheduler._inflight_token_block`).
    """
    if not isinstance(kv_config, dict):
        return False
    if kv_config.get("kv_role") == "kv_producer":
        return True
    return any(kv_config_has_producer(sub) for sub in kv_config.get("connectors", []))


def produced_no_handoff(seq: object) -> bool:
    """Whether a finishing request on a P/D producer has nothing to hand off.

    True when it was aborted or rejected as unschedulable, or when its prompt
    prefill never completed on this scheduler (`Sequence.prefill_completed`).
    Both reasons end a request that is leaving the waiting queue, so it holds
    no blocks: one that never ran has no KV and no first token, and one that
    ran, was preempted and is then rejected has had its blocks freed. A
    producer then publishes a cancellation and keeps no send claim.
    """
    reason = getattr(seq, "leave_reason", None) or ""
    return (
        reason == "aborted"
        or reason.startswith("unschedulable")
        or not getattr(seq, "prefill_completed", True)
    )


@dataclass(frozen=True)
class SaveOperationId:
    """Exact identity of one scheduler-issued PAGE/SLOT save generation.

    A request can emit several overlapping asynchronous saves. The
    scheduler-lifetime ``generation`` prevents delayed or duplicated TP-worker
    completions for one save from completing another.
    """

    req_id: ReqId
    generation: int

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("save operation generation must be nonnegative")


SaveCompletionId = ReqId | SaveOperationId


@dataclass(frozen=True)
class SaveSourceGroupId:
    """Exact source-safe identity for one batched PAGE staging group.

    ``ranges`` are the absolute token ranges copied from scheduler-owned GPU
    blocks into independent LMCache MemoryObjs by one ``batched_from_gpu``
    call.  The enclosing :class:`SaveOperationId` prevents a late callback for
    an older request lifecycle from releasing a newer lifecycle's blocks.
    """

    save_operation: SaveOperationId
    ranges: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.ranges:
            raise ValueError("save source group must contain at least one range")
        for start, end in self.ranges:
            if start < 0 or end <= start:
                raise ValueError(f"invalid save source range: {start}:{end}")

    @property
    def req_id(self) -> ReqId:
        return self.save_operation.req_id


@dataclass(frozen=True)
class LoadOperationId:
    """Exact identity of one scheduler-issued PAGE/SLOT load generation."""

    req_id: ReqId
    generation: int

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("load operation generation must be nonnegative")


LoadCompletionId = ReqId | LoadOperationId


def raw_req_id(completion: Any) -> ReqId:
    """The request id of a completion id, bare or tagged with a generation, in
    the type the engine compares against (`seq.id`)."""
    return getattr(completion, "req_id", completion)


def req_id_of(completion: Any) -> str:
    """`raw_req_id` as a string key."""
    return str(raw_req_id(completion))


@dataclass(frozen=True)
class StateStoreOperationId:
    """Exact identity of one hand-out of a state checkpoint to the CPU tier.

    Not keyed by request: by the time a state store lands, the request that
    produced the checkpoint is long gone and only the prefix hash remains. But
    the hash alone is not an identity -- the same prefix is stored again after
    an eviction or a load miss, and `KVOutputAggregator` tombstones every
    `(channel, operation_id)` it has taken quorum on, so a second store under a
    bare hash is dropped as a duplicate: its pin is never settled and its
    bytes are never re-indexed. `generation` is what separates the attempts.
    """

    prefix_hash: int
    generation: int

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("state store generation must be nonnegative")


@dataclass(frozen=True)
class StateTouchId:
    """One LRU refresh of a voted state image. Every TP worker reports on its
    own shard under this id, so the failure-dominant quorum says gone when any
    shard is. `generation` keeps repeated touches of one hash distinct
    identities.
    """

    prefix_hash: int
    generation: int


ConnectorCompletionId = (
    ReqId
    | SaveOperationId
    | SaveSourceGroupId
    | LoadOperationId
    | StateStoreOperationId
    | StateTouchId
)
ConnectorCompletionKey = tuple[str, ConnectorCompletionId]

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConnectorCompletion:
    """One terminal event emitted on a connector-owned completion channel.

    ``channel`` names the protocol owner without teaching generic transport
    layers what the event means.  ``operation_id`` correlates the same event
    across TP workers, and ``succeeded=False`` is failure-dominant when the TP
    aggregator combines worker reports.
    """

    channel: str
    operation_id: ConnectorCompletionId
    succeeded: bool

    def __post_init__(self) -> None:
        if not self.channel:
            raise ValueError("connector completion channel must be non-empty")
        if type(self.succeeded) is not bool:
            raise TypeError("connector completion succeeded must be bool")
        try:
            hash(self.operation_id)
        except TypeError as exc:
            raise TypeError(
                "connector completion operation_id must be hashable"
            ) from exc

    @property
    def key(self) -> ConnectorCompletionKey:
        return self.channel, self.operation_id


# Region roles used for producer-to-DCP-consumer relayout. The consumer stores
# both MLA and DSA index caches interleave-sharded; producer MLA bytes are
# token-contiguous, while producer preshuffled DSA index bytes require staging.
MLA_KV_ROLE = "mla.kv"
INDEX_CACHE_ROLE = "dsa.index_cache"
# FP4 splits the DSv4 CSA indexer into two PAGE regions -- packed data and
# e8m0 scales -- whose roles share this prefix. The names themselves are minted
# by DeepseekV4AttentionMetadataBuilder._indexer_page_pools; a transport only
# needs the prefix to tell the layout apart from the single-region FP8 one.
INDEX_CACHE_FP4_PREFIX = "dsv4.csa_indexer.fp4_"
# Producer gather callbacks need one staging slot per concurrent send worker.
# Mooncake and attention-pool allocation share this fallback so their defaults
# cannot drift independently.
DEFAULT_SHARDED_STAGING_WORKERS = 16


@dataclass
class KVTransferRegion:
    """One RDMA-registerable tensor region."""

    base_addr: int
    total_bytes: int
    unit_bytes: int  # bytes per block (block-indexed) or per slot (slot-indexed)
    # Unit `i` sits at `base_addr + total_bytes - (i+1) * unit_bytes` instead of
    # `base_addr + i * unit_bytes`. A pool that numbers its units back from its
    # end does so to keep adding one from relocating the rest; the region map
    # has to know, because both ends compute an address from the same id.
    reverse_indexed: bool = False
    # Stable semantic identity used by layout fingerprints. Physical addresses
    # and list positions are process-local implementation details; a named role
    # makes equal-sized planes distinguishable across code versions.
    semantic_role: str | None = None

    @staticmethod
    def unit_offset(
        index: int, total_bytes: int, unit_bytes: int, reverse_indexed: bool
    ) -> int:
        if reverse_indexed:
            return total_bytes - (index + 1) * unit_bytes
        return index * unit_bytes

    @staticmethod
    def chunk_sizes(total_bytes: int, unit_bytes: int, max_bytes: int) -> list[int]:
        """Split a region into MR chunks, each <= ``max_bytes`` and, apart from
        the last, a whole number of units, so no unit crosses an MR boundary.

        A unit larger than ``max_bytes`` cannot be aligned and is left to
        straddle.
        """
        sizes: list[int] = []
        offset = 0
        while offset < total_bytes:
            remaining = total_bytes - offset
            chunk = min(max_bytes, remaining)
            if chunk < remaining and chunk >= unit_bytes > 0:
                chunk -= chunk % unit_bytes
            sizes.append(chunk)
            offset += chunk
        return sizes

    def unit_addr(self, index: int) -> int:
        return self.base_addr + self.unit_offset(
            index, self.total_bytes, self.unit_bytes, self.reverse_indexed
        )


@dataclass(frozen=True)
class PageUnitSpec:
    """A PAGE unit's identity, `(namespace, field, layer)`, and its format.

    The same on every TP size and PP stage; heads per rank are `head_major_runs`.
    """

    namespace: str
    field: str
    # The owning module's `layer_num`, so a PP stage names a unit as the
    # unsplit model does.
    layer: int
    # Elements per token, per head where the unit is per head.
    dim: int
    dtype: str


def pair_units(
    local: Sequence[PageUnitSpec],
    consumer: Sequence[PageUnitSpec],
    first_layer: int = 0,
    end_layer: int | None = None,
) -> list[int]:
    """The consumer region each local unit lands in, matched by identity.

    Every consumer unit of layers `[first_layer, end_layer)` must be matched.
    """
    index: dict[tuple[str, str, int], int] = {}
    for i, spec in enumerate(consumer):
        key = (spec.namespace, spec.field, spec.layer)
        if key in index:
            raise ValueError(f"consumer publishes {key} twice")
        index[key] = i
    cmap = []
    for spec in local:
        i = index.get((spec.namespace, spec.field, spec.layer))
        if i is None:
            raise ValueError(f"consumer has no unit for {spec}")
        if consumer[i] != spec:
            raise ValueError(
                f"unit format mismatch: ours {spec}, consumer's {consumer[i]}"
            )
        cmap.append(i)
    if len(set(cmap)) != len(cmap):
        raise ValueError("two local units share one identity")
    owned = {
        i
        for i, spec in enumerate(consumer)
        if spec.layer >= first_layer and (end_layer is None or spec.layer < end_layer)
    }
    missing = sorted(owned.difference(cmap))
    if missing:
        raise ValueError(
            f"{len(missing)} consumer unit(s) of layers [{first_layer}, "
            f"{end_layer}) are not held here, e.g. {consumer[missing[0]]}"
        )
    return cmap


@dataclass(frozen=True)
class PageRegion:
    """One PAGE region and the tensor that aliases exactly its bytes.

    The region is the address form every transport reads (P/D, dense offload);
    the view is the tensor form LMCache MP registers. They describe the same
    bytes, so they travel as one value and cannot fall out of step. A producer
    that only has addresses leaves ``view`` None; LMCache MP then refuses the
    layout rather than register a partial one. Build one from a tensor with
    `atom.kv_transfer.disaggregation.page_region.page_region`.
    """

    region: KVTransferRegion
    view: Any = None
    # `(heads, widths)`: one run per width, each this rank's `heads` KV heads of
    # `width` B one after another. None: not per head (replicated).
    head_major_runs: tuple[int, tuple[int, ...]] | None = None
    unit_spec: PageUnitSpec | None = None


@dataclass
class KVTransferTensors:
    """Physical PAGE, SLOT, and compressor-only staging region contract.

    ``pages`` are forward-indexed, block-indexed PAGE units, each with its
    region and (when published) its tensor view; ``block_regions`` and
    ``block_tensor_views`` read them back.
    ``swa_block_regions`` is a legacy field name for complete reverse-indexed
    per-request SLOT units, including both compressor state and SWA.
    ``expected_full_slot_region_count`` makes a stateful layout's complete
    plane count explicit so registration can reject a missing plane.
    ``staging_region`` plus ``gather_slot``/``scatter_slot`` cover only the
    compressor-state PD staging pool and are invalid as sidecar SLOT sources.
    ``index_staging_region`` plus ``prepare_sharded_index`` and
    ``gather_sharded_index`` cover producer-side repacking of preshuffled index
    pages before DCP-sharded RDMA. The prepared indices are shared across index
    layers.

    ``tp_replication_factor`` describes byte-identical PAGE replicas, not the
    number of physical consumers. A value equal to tensor parallel size lets a
    remote cache store one copy while every TP worker still retrieves into its
    own local GPU cache. The declaration applies to every ``block_region``;
    mixed replicated/sharded layouts must leave it at ``1`` until the transfer
    protocol can describe replication per region group.
    """

    # Block-indexed PAGE regions with their views, indexed forward by block id.
    pages: list[PageRegion] = field(default_factory=list)
    slot_regions: list[KVTransferRegion] = field(default_factory=list)
    num_slots: int = 0
    # Optional producer-local -> consumer-global mapping for non-uniform block
    # region layouts. Uniform per-layer groups leave this unset and use the
    # connector's existing group-major inference.
    block_region_consumer_indices: list[int] | None = None
    # Legacy field name: full per-request SLOT regions keyed by pool group.
    # `unit_bytes` includes compressor state and SWA, not just one ring.
    swa_block_regions: list[KVTransferRegion] = field(default_factory=list)
    # Compressor-only PD staging; never a complete sidecar SLOT source.
    staging_region: KVTransferRegion | None = None
    staging_pool_size: int = 0
    gather_slot: Callable[[int, int], None] | None = None
    scatter_slot: Callable[[int, int], None] | None = None
    # Appended for positional compatibility with existing generic descriptors.
    expected_full_slot_region_count: int | None = None
    # Number of TP workers whose complete PAGE layout is byte-identical.
    # ``1`` means no cross-rank deduplication is safe.
    tp_replication_factor: int = 1
    # The attention metadata builder, published by `ModelRunner` after the tier
    # is built inside `register_kv_caches` -- the one place builder and connector
    # are both in scope. The kimi_k3 state tier reads its `state_runtime.
    # checkpoint_spec.layout_id` to fold the state geometry into every key. Typed
    # `object` because `types` must not import the model engine; None on every
    # layout that has no state tier to name. Declared here rather than set as a
    # loose runtime attribute so the field the connector reads is part of the
    # contract, not an undocumented assignment two layers away.
    state_backend: object | None = None
    # Producer-side DSA index-page staging. The callback fills one pool slot
    # with compact destination pages and returns (base_addr, page_count).
    index_staging_region: KVTransferRegion | None = None
    index_staging_pool_size: int = 0
    index_staging_chunk_pages: int = 0
    gather_sharded_index: Callable[..., tuple[int, int]] | None = None
    # Appended after the original staging fields for positional compatibility.
    prepare_sharded_index: Callable[..., Any] | None = None
    # Native PAGE-backed state image contract. The spec names the exact codec
    # and image geometry; the callback restores that image into an Active SLOT
    # after a remote retrieve has finished writing its PAGE units. These are
    # intentionally untyped model-engine objects to keep this module free of
    # model-engine imports. The PAGE tensor views retain the source allocations;
    # neither field asks the connector to snapshot a complete live SLOT.
    paged_state_checkpoint_spec: object | None = None
    execute_paged_state_copies: Callable[..., None] | None = None
    # Same declaration for PAGE-backed native state checkpoint images. Kept
    # separate so future layouts can describe PAGE and recurrent-state
    # replication independently. Appended for positional compatibility.
    native_state_tp_replication_factor: int = 1
    # How many leading `block_regions` make up one native checkpoint PAGE unit.
    # A draft with a pool of its own appends its regions after the target's;
    # those are ordinary PAGE KV, never part of the state image. None means
    # every region. Appended for positional compatibility.
    paged_state_region_count: int | None = None
    # `slot_regions`' twin of `block_region_consumer_indices`: where each
    # region sits in a whole-model peer's slot region list, for a layout the
    # connector's group-major inference (layer l of group g at
    # g * (peer regions / groups) + `start_layer` + l) cannot place: a PP stage
    # of a hybrid, whose slot regions count recurrent layers only.
    slot_region_consumer_indices: list[int] | None = None
    # Per slot region, the byte runs one unit splits into, each sharded
    # contiguously over TP ranks: a peer at k times this side's TP holds the
    # q-th k-th of every run, concatenated in run order. None for a region
    # that cannot be split; a region in `slot_region_tp_replicated` ignores
    # its segments and moves whole.
    slot_region_tp_segments: list[tuple[int, ...] | None] | None = None
    # Per slot region, whether every TP rank holds the same unit (ReplaySSM's
    # cursor), so a peer at any TP size takes it whole instead of a shard.
    slot_region_tp_replicated: list[bool] | None = None
    # Muse Spark's hybrid KV with the window checkpoint: the reader of a window image's PAGE units that the Store offload worker gathers a tail with
    # (`SwaWindowExport`, bound by the worker to its tail codec). Untyped to keep this module free of model-engine imports; None elsewhere. Appended
    # for positional compatibility.
    window_export: object | None = None
    # Scheduler blocks the PAGE regions are addressed in. `init=False` because
    # a backend cannot answer it: `req.block_ids` is the scheduler's id space,
    # and a backend counts in its own page -- a different unit even where it is
    # the same number. Set through `set_block_count`.
    num_blocks: int = field(init=False, default=0)

    @property
    def block_regions(self) -> tuple[KVTransferRegion, ...]:
        """Every PAGE region, in publication order (read-only; add `pages`)."""
        return tuple(page.region for page in self.pages)

    @property
    def block_tensor_views(self) -> tuple[Any, ...]:
        """The published views, each a zero-copy byte alias of its region.

        ``uint8 [num_units, 1, unit_bytes]``: the last two dimensions are
        opaque copy geometry for LMCache MP, not a token/head layout. Empty when
        the producer published addresses only.
        """
        return tuple(page.view for page in self.pages if page.view is not None)

    def without_slots(self) -> KVTransferTensors:
        """A copy without the live request SLOTs a composite P/D connector
        publishes, for an offload tier that rebuilds state by replay; the shared
        descriptor stays intact for the other connector."""
        pages = copy(self)
        pages.num_slots = 0
        pages.slot_regions = []
        return pages

    def merge_pages_and_slot_regions(self, other: KVTransferTensors) -> None:
        """Append another contributor's PAGE units (a draft's own pool), or its
        per-request slot regions (a draft window kept as state).

        Replication is a whole-PAGE declaration: one sharded contributor makes
        the combined object sharded even when this one alone is replicated.
        """
        if other.slot_regions:
            # Only one has them: `ModelRunner._draft_state_owner` refuses two.
            self.slot_regions = list(other.slot_regions)
            self.num_slots = other.num_slots
            self.slot_region_consumer_indices = other.slot_region_consumer_indices
            self.slot_region_tp_segments = other.slot_region_tp_segments
            self.slot_region_tp_replicated = other.slot_region_tp_replicated
        if not other.pages:
            return
        self.pages.extend(other.pages)
        self.tp_replication_factor = math.gcd(
            self.tp_replication_factor, other.tp_replication_factor
        )

    def set_block_count(self, num_blocks: int) -> None:
        """Fix the block id space, and check every region is in it.

        Called once the last contributor's regions are in; a draft's are merged
        after construction (`merge_pages_and_slot_regions`), so this cannot be a
        `__post_init__`.

        A region that does not divide into exactly `num_blocks` units was
        registered in some other unit. Both ends would still agree on
        `base + id * unit_bytes` and disagree on the stride, so the wrong bytes
        move and nothing reports it.
        """
        for i, region in enumerate(self.block_regions):
            name = region.semantic_role or i
            if not region.unit_bytes or region.total_bytes % region.unit_bytes:
                raise ValueError(
                    f"PAGE region {name} does not divide into whole blocks: "
                    f"{region.total_bytes} B in units of {region.unit_bytes} B"
                )
            held = region.total_bytes // region.unit_bytes
            if held != num_blocks:
                raise ValueError(
                    f"PAGE region {name} holds {held} blocks but the scheduler "
                    f"addresses {num_blocks}; it is registered in some unit "
                    "other than the scheduler's block"
                )
        self.num_blocks = num_blocks


@dataclass
class KVConnectorOutput:
    """Per-worker snapshot of finished KV cache transfers.

    Each TP worker produces one of these per scheduler step.  The
    :class:`KVOutputAggregator` combines them to determine which
    request IDs have finished on *all* workers.

    Attributes:
        finished_sending: Request IDs whose KV send completed on this worker.
        finished_recving: Request IDs whose KV receive completed on this worker.
        failed_recving: Request IDs whose KV receive failed on this worker.
        finished_saving: Exact save generations whose local fire-and-forget
            PAGE work completed (legacy connectors may still report request IDs).
        finished_loading: Exact offload load generations that completed (legacy
            connectors may still report request IDs).
        failed_loading: Exact offload load generations that failed (legacy
            connectors may still report request IDs).
        connector_completions: Terminal events on connector-owned channels.
            Generic composite/aggregation layers transport these opaquely;
            channel owners interpret them after TP aggregation.
        expected_finished_count: How many finished notifications should be
            expected per request (used by the aggregator).
    """

    finished_sending: set[ReqId] = field(default_factory=set)
    finished_recving: set[ReqId] = field(default_factory=set)
    failed_recving: set[ReqId] = field(default_factory=set)
    finished_saving: set[SaveCompletionId] = field(default_factory=set)
    finished_loading: set[LoadCompletionId] = field(default_factory=set)
    failed_loading: set[LoadCompletionId] = field(default_factory=set)
    expected_finished_count: int = 0
    connector_completions: set[ConnectorCompletion] = field(default_factory=set)
    # Final P/D metadata travels with successful receive completion. The TP
    # aggregator validates agreement and discards it on any worker failure.
    received_handoffs: dict[ReqId, PrefillHandoff] = field(default_factory=dict)

    def is_empty(self) -> bool:
        """Return True if no transfers finished on this worker."""
        return (
            not self.finished_sending
            and not self.finished_recving
            and not self.failed_recving
            and not self.finished_saving
            and not self.finished_loading
            and not self.failed_loading
            and not self.connector_completions
            and not self.received_handoffs
        )

    def __repr__(self) -> str:
        return (
            f"KVConnectorOutput(sending={self.finished_sending}, "
            f"recving={self.finished_recving}, "
            f"failed_recving={self.failed_recving}, "
            f"finished_saving={self.finished_saving}, "
            f"loading={self.finished_loading}, "
            f"failed_loading={self.failed_loading}, "
            f"connector_completions={self.connector_completions})"
        )


@dataclass
class ReqMeta:
    """Per-request metadata needed for KV cache transfer.

    Captures both local and remote block locations together with
    networking information to reach the remote engine.
    """

    local_block_ids: list[int]
    remote_block_ids: list[int]
    remote_host: str
    remote_port: int
    remote_handshake_port: int
    remote_engine_id: str
    tp_size: int
    remote_dp_size: int
    remote_dp_rank: int = 0
    remote_pp_size: int = 1
    remote_tp_size: int = 0
    transfer_id: TransferId = 0
    local_slot_index: int = -1
    # Producer's final committed state slot. This is distinct from
    # `local_slot_index`, which is the consumer destination slot. Prefix
    # checkpointing may move the producer request after admission.
    remote_slot_index: int = -1

    # PD incremental: blocks already in decode's prefix cache; both sides
    # skip block_ids[:num_computed_blocks]. 0 = full transfer.
    num_computed_blocks: int = 0
    # How many producer blocks correspond to one destination block. 1 when
    # producer and consumer share a DCP world, consumer dcp_size when the
    # producer is unsharded.
    src_block_skip_factor: int = 1
    # The request's SWA ring slot, as a one-element list so it zips with the
    # region loop like block ids do. Empty for backends with no SWA state.
    local_swa_block_ids: list[int] = field(default_factory=list)
    remote_swa_block_ids: list[int] = field(default_factory=list)
    chunked_transfer: bool = False
    num_prompt_tokens: int = 0
    prefill_handoff: dict | None = None
    prefill_aborted: bool = False
    prompt_digest: str | None = None


@dataclass
class RemoteAllocInfo:
    """Allocation information received from the remote (decode) side."""

    block_ids: list[int] = field(default_factory=list)
    writes_done: int = 0
    decode_dp_rank: int = 0
    transfer_offset: tuple[list[int], list[int], list[int]] | None = None


@dataclass
class RemoteMeta:
    """Minimal metadata describing a remote block allocation."""

    block_ids: list[int]
    host: str
    port: int
    engine_id: str
    request_id: str


class ConnectorMetadata:
    """Snapshot of pending KV transfer requests, passed from scheduler to workers.

    The scheduler populates this each step with new receive / save requests,
    and the worker-side connector consumes it in ``start_load_kv``.
    """

    #: Attributes whose truthiness means "the worker has something to do this
    #: step". A subclass **extends** this rather than replacing it, and owns
    #: only its own fields -- which is the point: the engine drops metadata
    #: that reports no work, so a field added to a subclass and not listed
    #: here leaves every request parked against it waiting for a report nobody
    #: was asked to produce. Keeping the list next to the fields it names is
    #: what makes that omission local instead of a shared table three
    #: connector families have to remember to edit.
    WORK_FIELDS: tuple[str, ...] = (
        "reqs_to_recv",
        "reqs_to_save",
        "reqs_to_send",
        "reqs_in_batch",
        "reqs_not_processed",
        "chunked_admissions",
        "reqs_to_release",
    )

    def __init__(self) -> None:
        self.reqs_to_recv: dict[ReqId, ReqMeta] = {}
        self.reqs_to_save: dict[ReqId, ReqMeta] = {}
        self.reqs_to_send: dict[ReqId, float] = {}
        self.reqs_in_batch: set[ReqId] = set()
        self.reqs_not_processed: set[ReqId] = set()
        self.request_id_to_transfer_id: dict[ReqId, TransferId] = {}
        # Register P logical requests before allocating source blocks. Workers
        # report D readiness through the existing TP/PP completion channel.
        self.chunked_admissions: dict[ReqId, TransferId] = {}
        # A consumer's receives that ended before they were allocated, whose
        # producer still holds their source (`dropped_receive`).
        self.reqs_to_release: dict[ReqId, ReqMeta] = {}

    def has_work(self) -> bool:
        """Whether the worker has anything to do with this snapshot."""
        return any(bool(getattr(self, name, None)) for name in self.WORK_FIELDS)

    @staticmethod
    def _build_req_meta(
        req_id: ReqId,
        local_block_ids: list[int],
        kv_transfer_params: dict[str, Any],
        local_swa_block_ids: list[int] | None = None,
    ) -> ReqMeta:
        """Construct a :class:`ReqMeta` from raw transfer parameters."""
        return ReqMeta(
            local_block_ids=local_block_ids,
            remote_block_ids=kv_transfer_params.get("remote_block_ids"),
            local_swa_block_ids=local_swa_block_ids or [],
            remote_swa_block_ids=kv_transfer_params.get("remote_swa_block_ids", []),
            remote_engine_id=kv_transfer_params.get("remote_engine_id"),
            remote_host=kv_transfer_params.get("remote_host"),
            remote_port=kv_transfer_params.get("remote_port"),
            remote_handshake_port=kv_transfer_params.get("remote_handshake_port"),
            remote_dp_size=int(kv_transfer_params.get("remote_dp_size") or 1),
            remote_dp_rank=int(kv_transfer_params.get("remote_dp_rank") or 0),
            remote_pp_size=kv_transfer_params.get("remote_pp_size", 1),
            remote_tp_size=kv_transfer_params.get("remote_tp_size", 0),
            tp_size=(
                kv_transfer_params.get("tp_size")
                if "tp_size" in kv_transfer_params
                else kv_transfer_params.get("remote_tp_size", 1)
            ),
            transfer_id=kv_transfer_params.get("transfer_id", 0),
            local_slot_index=kv_transfer_params.get("local_slot_index", -1),
            remote_slot_index=kv_transfer_params.get("remote_slot_index", -1),
            num_computed_blocks=kv_transfer_params.get("num_computed_blocks", 0),
            src_block_skip_factor=kv_transfer_params.get("src_block_skip_factor", 1),
            chunked_transfer=kv_transfer_params.get("chunked_transfer", False),
            num_prompt_tokens=kv_transfer_params.get("num_prompt_tokens", 0),
            prefill_handoff=kv_transfer_params.get("prefill_handoff"),
            prefill_aborted=kv_transfer_params.get("prefill_aborted", False),
            prompt_digest=kv_transfer_params.get("prompt_digest"),
        )

    def add_new_req_to_save(
        self,
        request_id: ReqId,
        local_block_ids: list[int],
        kv_transfer_params: dict[str, Any],
        local_swa_block_ids: list[int] | None = None,
    ) -> None:
        self.reqs_to_save[request_id] = self._build_req_meta(
            request_id, local_block_ids, kv_transfer_params, local_swa_block_ids
        )

    def add_new_req_to_recv(
        self,
        request_id: ReqId,
        local_block_ids: list[int],
        kv_transfer_params: dict[str, Any],
        local_swa_block_ids: list[int] | None = None,
    ) -> None:
        self.reqs_to_recv[request_id] = self._build_req_meta(
            request_id, local_block_ids, kv_transfer_params, local_swa_block_ids
        )


def dropped_receive(seq: Any) -> ReqMeta | None:
    """The receive of a consumer's request that ended, aborted or refused, before it
    was allocated (which clears ``do_remote_prefill``), else None. No transfer asks for
    its source, so the producer holds that until the consumer says so."""
    params = seq.kv_transfer_params or {}
    if not params.get("do_remote_prefill"):
        return None
    try:
        return ConnectorMetadata._build_req_meta(seq.id, [], params)
    except (TypeError, ValueError):
        logger.warning(
            "req %s: ended before its receive was allocated, and its transfer params "
            "name no producer to release it",
            seq.id,
            exc_info=True,
        )
        return None


#: Fallback for objects that are not `ConnectorMetadata` -- test doubles and
#: duck-typed sub-metas. Real metadata answers through `has_work`; this list is
#: deliberately not the place to register a new field.
_DUCK_TYPED_WORK_FIELDS = (
    "requests",
    "state_loads",
    "state_stores",
    "lookup_requests_in_step",
    "reqs_to_recv",
    "reqs_to_save",
    "reqs_to_send",
    "reqs_in_batch",
    "reqs_not_processed",
)


def connector_metadata_has_work(metadata: object | None) -> bool:
    """Return whether connector metadata contains dispatchable work.

    Asks the metadata rather than inspecting it, so that each connector family
    declares its own work fields next to where it defines them. The engine
    drops a snapshot that reports nothing, so an unreported field is a
    permanently parked request, not a wasted step.
    """
    if metadata is None:
        return False
    probe = getattr(metadata, "has_work", None)
    if callable(probe):
        return bool(probe())
    return any(bool(getattr(metadata, name, None)) for name in _DUCK_TYPED_WORK_FIELDS)
