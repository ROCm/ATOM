# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The protocol between ATOM's ``lmcache_mp`` framework and a storage backend.

ATOM keeps the request lifecycle: scheduling, lookups on its lookup thread,
transfers on its transfer thread, deadlines, TP/DCP placement and native-state
restore. A backend owns everything that talks to its server: registration,
request conversion, lookup and transfer I/O, and shutdown. The backend is
loaded from ``module:SPEC`` (`BackendSpec`); ATOM's in-repo LMCache backend
(``mp/_lmcache_backend.py``) is the reference implementation, and
``mp/conformance/`` replays the contract below against any backend on a CPU.

This module imports only the standard library and torch (plus ATOM's
``CallRefused``, with a stand-in when vendored outside ATOM), so a backend and
the conformance kit can import it without ATOM's GPU stack.

Contract shared by every method (one row per method in the tables below):

========================  ==================  ===========  ===================================  ==========
Method                    Called on           May block    An exception means                   Idempotent
========================  ==================  ===========  ===================================  ==========
``make_lookup``           scheduler init      yes          startup fails                        --
``make_transfer``         worker init         yes          startup fails                        --
``ChunkHasher.chain``     scheduler thread    no           ``ValueError``: caller bug           pure
``submit_lookup``         lookup thread       no           ``SubmissionRefused``: not sent;     same session -> same ticket
                                                           anything else: treat as sent
``LookupTicket.acked``    lookup thread       no           ack failed, no lock held             yes
``poll_lookup``           lookup thread       no           status failed, locks may be held     repeatable
``requery_lookup``        lookup thread       no           not re-sent; ATOM counts the try     --
``release_locks``         lookup thread       no           logged by ATOM, locks left to TTL    no
``cleanup``/``end_session`` scheduler/lookup  no           logged by ATOM                       yes
``register``              worker init         yes          ATOM closes the backend, re-raises   once
``submit_save/_load``     transfer thread     no           ``ValueError``: caller bug, not      ATOM de-dups
                                                           sent; ``SubmissionRefused``: not
                                                           sent; anything else: maybe sent
``TransferHandle.*``      transfer/forward    no           ATOM fail-stops (should not raise)   yes
``close``                 shutdown            bounded      logged by ATOM                       yes
========================  ==================  ===========  ===================================  ==========

A ``ValueError`` from a submission is a request that breaks this protocol
(`TransferRequest.validate`, `NativeStateSpec.expand_block_ids`), found before
anything is sent; a backend runs those checks first. ATOM checks the same
before it submits, so it never sends such a request; should one still raise,
ATOM treats it like any other non-refusal. ``SubmissionRefused`` is a valid
request this backend cannot serve.

"Lookup thread" is ATOM's lookup driver or, without it, the scheduler thread;
ATOM serializes every call into one ``LookupBackend`` under one lock, so a
backend needs no locking of its own on that side. On the worker side ATOM calls
``submit_*`` from a single transfer thread (or the forward thread) and polls
handles from the forward thread or that same thread, never concurrently with
``register`` or ``close``.

Two rules a backend must keep:

* A handle may own an imported interprocess event. Destroying one off the
  forward thread can stall that thread's own event calls for milliseconds to
  seconds on ROCm, so ATOM drops every handle on the forward thread, once
  ``TransferHandle.releasable()`` says nothing else holds what it owns. A
  backend's own threads must not drop the last reference to such an event.
* A backend never calls back into ATOM. Its own threads (heartbeat,
  re-registration) report through handle state and ``stats()``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import torch

try:
    from atom.kv_transfer.offload.kv_store.client import CallRefused
except ImportError:  # a copy vendored outside ATOM (a backend's own CI)

    class CallRefused(RuntimeError):  # type: ignore[no-redef]
        """Stand-in for ATOM's ``kv_store.client.CallRefused``: nothing was sent."""


# Protocol versions ATOM speaks, highest last. A backend lists its own in
# `BackendSpec.api_versions`; the highest version both list is used. A new
# minor version only adds optional fields with defaults that keep the old
# behavior; a new major version may change meaning.
API_VERSIONS: tuple[tuple[int, int], ...] = ((1, 0),)

# Bytes of one chunk hash in `TransferRequest.hashes` and lookup hashes.
CHUNK_HASH_BYTES = 32

#: Raised by ``submit_lookup`` / ``submit_save`` / ``submit_load`` when the
#: backend refused the call before anything reached its server, e.g. a request
#: it cannot convert. It is the KV-store layer's ``CallRefused``: one meaning,
#: "nothing was sent", across ATOM's offload backends. Any other exception from
#: a submission means the server may have taken the request.
SubmissionRefused = CallRefused


def negotiate_api_version(
    backend_versions: Sequence[tuple[int, int]],
    atom_versions: Sequence[tuple[int, int]] = API_VERSIONS,
) -> tuple[int, int]:
    """The highest protocol version both sides list.

    Raises:
        ValueError: The two lists share no version. ATOM does not fall back to
            another backend in that case; the operator picks one.
    """

    common = {tuple(v) for v in backend_versions} & {tuple(v) for v in atom_versions}
    if not common:
        raise ValueError(
            f"no common lmcache_mp backend API version: backend speaks "
            f"{sorted(tuple(v) for v in backend_versions)}, ATOM speaks "
            f"{sorted(atom_versions)}"
        )
    return max(common)


# ---------------------------------------------------------------------------
# TP / DCP placement (option B1 of ROCm/ATOM#3231)
# ---------------------------------------------------------------------------


def validate_replication(tp_replicas: int, dcp_shards: int) -> None:
    """Check one group's replication factors.

    ``tp_replicas`` consecutive ranks hold the group's data; under decode
    context parallelism they split it into ``dcp_shards`` token shards, rank
    ``w`` holding shard ``w % dcp_shards``. Each shard is then held by
    ``tp_replicas // dcp_shards`` ranks, so ``tp_replicas`` must be a multiple
    of ``dcp_shards``.

    Raises:
        ValueError: A factor is not a positive integer, or ``tp_replicas`` is
            not a multiple of ``dcp_shards``.
    """

    for name, value in (("tp_replicas", tp_replicas), ("dcp_shards", dcp_shards)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if tp_replicas % dcp_shards:
        raise ValueError(
            f"tp_replicas ({tp_replicas}) must be a multiple of dcp_shards "
            f"({dcp_shards})"
        )


def kv_owner(worker_id: int, tp_replicas: int, dcp_shards: int) -> int:
    """The rank that submits, and keys, the object rank ``worker_id`` holds.

    ``owner(w) = w - w % tp + w % dcp``: the first rank of ``w``'s TP block
    that holds ``w``'s shard. This is LMCache's rule (``get_kv_worker_ids``);
    it is normative for every backend. Exactly the ranks with
    ``kv_owner(w) == w`` submit saves for the group, one per object, so with
    ``dcp_shards > 1`` no shard is left out.
    """

    validate_replication(tp_replicas, dcp_shards)
    return worker_id - worker_id % tp_replicas + worker_id % dcp_shards


def kv_submitters(
    world_size: int, tp_replicas: int, dcp_shards: int
) -> tuple[int, ...]:
    """Every rank in ``range(world_size)`` that owns (submits) its object."""

    validate_replication(tp_replicas, dcp_shards)
    if world_size % tp_replicas:
        raise ValueError(
            f"world size {world_size} is not a multiple of tp_replicas {tp_replicas}"
        )
    return tuple(
        w for w in range(world_size) if kv_owner(w, tp_replicas, dcp_shards) == w
    )


# ---------------------------------------------------------------------------
# What a backend may read before and after it connects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParallelView:
    """This process's place in the KV world, uncollapsed.

    ``worker_id`` is the TP rank inside one DP replica; ATOM no longer folds
    replicated ranks together. Which ranks share an object is per group
    (`KernelGroup.tp_replicas` / ``dcp_shards``). The scheduler side passes
    ``worker_id=0``. Only ``pp_size == 1`` exists in API 1.x.
    """

    world_size: int
    worker_id: int
    tp_size: int
    dcp_size: int = 1
    pp_size: int = 1

    def __post_init__(self) -> None:
        if self.pp_size != 1:
            raise ValueError("lmcache_mp API 1.x supports pipeline parallel size 1")
        if not 0 <= self.worker_id < self.world_size:
            raise ValueError(
                f"worker {self.worker_id} is outside [0, {self.world_size})"
            )


@dataclass(frozen=True)
class ConfigView:
    """The configuration a backend may read, frozen at startup.

    ``kv_transfer_config`` is the connector's own block as the user wrote it,
    ``kv_connector_extra_config`` included; a backend reads its own keys there
    (for LMCache, ``lmcache.*``). ``block_size`` is the tokens one block-table
    entry covers (the physical block size times the DCP size).
    """

    kv_role: str
    block_size: int
    model_name: str
    kv_transfer_config: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    state_replay_tokens: int = 0

    @property
    def extra_config(self) -> Mapping[str, Any]:
        """``kv_connector_extra_config``, or the block itself when it has none."""
        extra = self.kv_transfer_config.get(
            "kv_connector_extra_config", self.kv_transfer_config
        )
        return extra if isinstance(extra, Mapping) else {}


@dataclass(frozen=True)
class StaticCaps:
    """What a backend can do, decided from configuration alone.

    Every field defaults to False, so a field added in a later minor version
    never switches on behavior an older backend did not ask for. ATOM reads
    these before any server is contacted (connector registration, admission).
    """

    # The backend is a KV offload tier (`KVConnectorFactory.register(offload=)`).
    offload: bool = False
    # One store every DP rank reads (`shared_tier=`).
    shared_tier: bool = False
    # It copies whole blocks of every published PAGE region, so a layer may
    # publish extra planes (`copies_whole_block_regions=`).
    copies_whole_block_regions: bool = False
    # It stores PAGE checkpoint images (native state, `reads_page_images=`).
    native_state: bool = False
    # It serves the bounded state replay (DeepSeek-V4 replay).
    bounded_replay: bool = False
    # `submit_lookup` never blocks, so ATOM may send lookups early from its
    # lookup driver. False: ATOM looks up only at admission.
    async_lookup: bool = False
    # It may coexist with resident-grid kernels (mono). Only "may": the
    # backend must confirm it at runtime (`RuntimeCaps.host_waits_producer`)
    # before ATOM admits mono in a later version.
    may_be_resident_grid_safe: bool = False


@dataclass(frozen=True)
class RuntimeCaps:
    """What the connected server agreed to, known once ``make_transfer``
    returned. Every field defaults to False."""

    # ATOM may pass a fence it recorded itself and reuses (`fence_recorded`).
    accepts_recorded_fences: bool = False
    # The backend records its own producer event on the submitting thread's
    # stream. ATOM then keeps submissions on the forward thread, where that
    # stream is the forward's.
    records_own_events: bool = False
    # Save handles report finished sub-ranges (`take_completed_ranges`).
    reports_completed_ranges: bool = False
    # The server takes caller chunk hashes (`TransferRequest.hashes`).
    caller_chunk_hashes: bool = False
    # The server waits for producer events on the host, never with a GPU
    # stream wait, so it cannot deadlock with a resident grid.
    host_waits_producer: bool = False
    # The server keeps one object group per kernel group, so groups of one
    # layout may carry different replication factors (`StoreLayout.validate`).
    separate_object_groups: bool = False


# ---------------------------------------------------------------------------
# Descriptors ATOM produces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelGroup:
    """One registration identity: tensors that share a copy kernel and one
    engine block-id space.

    ``engine_group_id`` selects which block-id list of a transfer applies;
    ids are dense from 0, and several groups may share one id (PAGE regions
    of different shapes all use engine group 0). ``tokens_per_block`` is the
    tokens one engine block id covers in this group. ``sw_size_tokens`` is the
    sliding window (-1: none); ``recurrent_state`` marks state snapshots;
    ``extra_object_group_tag`` is 0 for regular groups.

    ``tp_replicas`` / ``dcp_shards``: see `validate_replication`. ATOM submits
    a save for the group only from ranks where `kv_owner` is the rank itself.
    """

    tensor_names: tuple[str, ...]
    engine_group_id: int
    tokens_per_block: int
    sw_size_tokens: int = -1
    recurrent_state: bool = False
    extra_object_group_tag: int = 0
    tp_replicas: int = 1
    dcp_shards: int = 1


@dataclass(frozen=True)
class NativeStateSpec:
    """A PAGE-backed state checkpoint: how an image sits in PAGE units, and
    how a transfer names it.

    An image of ``image_bytes`` occupies ``units_per_checkpoint`` PAGE units of
    ``page_unit_bytes`` (the last one partly). ``slot_bytes`` is the Active SLOT
    it restores into; ``layout_id`` names the image layout. With ``images``
    False the layout registers no image group and transfers move PAGE alone
    (a bounded replay rebuilds the state).

    Block ids of a native transfer (`expand_block_ids`): the layout registers
    PAGE as engine group 0 and image ordinal ``j`` as engine group ``1 + j``,
    one chunk per block. A transfer of ``n`` chunks names, per group:

    * group 0: the PAGE block ids of the range, as given: ``n`` times the
      PAGE blocks one chunk spans (``chunk_tokens`` over engine group 0's
      ``tokens_per_block``);
    * group ``1 + j``: ``n - 1`` times ``-1`` (the server's empty block), then
      the image's ``j``-th PAGE unit id at the final chunk.

    A boundary image is indivisible, so all its groups appear at the same final
    chunk; earlier chunks carry PAGE only. A range of 0 chunks names nothing.
    """

    layout_id: str
    page_unit_bytes: int
    image_bytes: int
    slot_bytes: int
    units_per_checkpoint: int
    images: bool = True

    def expand_block_ids(
        self,
        page_block_ids: Sequence[int],
        state_units: Sequence[int],
        num_chunks: int,
        *,
        blocks_per_chunk: int,
    ) -> list[list[int]]:
        """One block-id list per engine group for one native transfer.

        ``page_block_ids`` are the PAGE block ids of the transfer's
        ``num_chunks`` chunks, ``blocks_per_chunk`` per chunk (the backend's
        ``chunk_tokens`` over engine group 0's ``tokens_per_block``). Neither
        count is derived from the other: a mismatch is a caller bug.

        Raises:
            ValueError: ``blocks_per_chunk`` is not a positive integer or
                ``num_chunks`` a non-negative one, ``page_block_ids`` is not
                ``num_chunks * blocks_per_chunk`` long, ``state_units`` is not
                empty and not exactly ``units_per_checkpoint`` long, or it is
                not empty while the layout has no images, or a non-empty image
                comes with ``num_chunks < 1``.
        """

        if type(blocks_per_chunk) is not int or blocks_per_chunk < 1:
            raise ValueError(
                "blocks_per_chunk must be a positive integer, got "
                f"{blocks_per_chunk!r}"
            )
        if type(num_chunks) is not int or num_chunks < 0:
            raise ValueError(
                f"num_chunks must be a non-negative integer, got {num_chunks!r}"
            )
        pages = [int(block) for block in page_block_ids]
        units = [int(unit) for unit in state_units]
        if len(pages) != num_chunks * blocks_per_chunk:
            raise ValueError(
                f"{num_chunks} chunks of {blocks_per_chunk} PAGE blocks need "
                f"{num_chunks * blocks_per_chunk} PAGE block ids, got {len(pages)}"
            )
        if not units:
            return [pages]
        if not self.images:
            raise ValueError("a layout without images transfers no state units")
        if len(units) != self.units_per_checkpoint:
            raise ValueError(
                f"a state image needs {self.units_per_checkpoint} units, "
                f"got {len(units)}"
            )
        if num_chunks < 1:
            raise ValueError("a state image needs a transfer of at least one chunk")
        return [pages] + [[-1] * (num_chunks - 1) + [unit] for unit in units]


@dataclass(frozen=True)
class StoreLayout:
    """Everything one worker registers: named block-major tensors, the kernel
    groups that read them, and the native-state spec when there is one.

    Tensor order is the iteration order of ``tensors``; a backend that needs
    indices resolves ``KernelGroup.tensor_names`` against it. Every tensor
    belongs to exactly one group. ``num_blocks`` is the engine block count.
    """

    tensors: Mapping[str, torch.Tensor]
    groups: tuple[KernelGroup, ...]
    num_blocks: int
    native_state: NativeStateSpec | None = None

    def validate(self, *, separate_object_groups: bool = False) -> None:
        """Check the layout before it is registered.

        Without ``separate_object_groups`` the server folds every kernel group
        of a layout into one object group and folds their replication factors
        (``tp`` the minimum, ``dcp`` the maximum), while ATOM picks submitters
        per group. So all groups must then carry the same
        ``(tp_replicas, dcp_shards)``. A backend whose server keeps one object
        group per kernel group (LMCache ``--separate-object-groups``) says so in
        `RuntimeCaps.separate_object_groups` and lifts the rule.

        Raises:
            ValueError: An empty layout, unknown, unclaimed or doubly claimed
                tensor names, engine group ids that are not dense from 0, bad
                replication factors, or mixed factors where they must agree.
        """

        if not self.groups:
            raise ValueError("a store layout needs at least one kernel group")
        if not self.tensors:
            raise ValueError("a store layout needs at least one tensor")
        if type(self.num_blocks) is not int or self.num_blocks < 1:
            raise ValueError(
                f"num_blocks must be a positive integer, got {self.num_blocks!r}"
            )
        claimed: dict[str, int] = {}
        for index, group in enumerate(self.groups):
            if not group.tensor_names:
                raise ValueError(f"kernel group {index} names no tensors")
            if type(group.tokens_per_block) is not int or group.tokens_per_block < 1:
                raise ValueError(
                    f"kernel group {index} covers {group.tokens_per_block!r} tokens "
                    "per block"
                )
            validate_replication(group.tp_replicas, group.dcp_shards)
            for name in group.tensor_names:
                if name not in self.tensors:
                    raise ValueError(
                        f"kernel group {index} names unknown tensor {name!r}"
                    )
                if name in claimed:
                    raise ValueError(
                        f"tensor {name!r} is in kernel groups {claimed[name]} and {index}"
                    )
                claimed[name] = index
        unclaimed = [name for name in self.tensors if name not in claimed]
        if unclaimed:
            raise ValueError(f"tensors {unclaimed[:4]} belong to no kernel group")
        ids = {group.engine_group_id for group in self.groups}
        if ids != set(range(len(ids))):
            raise ValueError(
                f"engine group ids must be dense from 0, got {sorted(ids)}"
            )
        factors = {(group.tp_replicas, group.dcp_shards) for group in self.groups}
        if len(factors) > 1 and not separate_object_groups:
            raise ValueError(
                "kernel groups of one layout share an object group on the server, "
                f"so they must carry the same (tp_replicas, dcp_shards); got "
                f"{sorted(factors)}"
            )

    def submits(self, worker_id: int) -> bool:
        """Whether rank ``worker_id`` submits saves for this layout.

        With uniform factors (`validate`) one answer covers every group.
        """
        group = self.groups[0]
        return kv_owner(worker_id, group.tp_replicas, group.dcp_shards) == worker_id


@dataclass(frozen=True)
class TransferRequest:
    """One save or load of the tokens ``[start, end)`` of a session.

    ``block_ids``: the PAGE (engine group 0) block ids of ``[start, end)``,
    one per ``ConfigView.block_size`` tokens. For a native transfer the
    backend expands them with `NativeStateSpec.expand_block_ids`, using
    ``state_units`` (the boundary image's PAGE unit ids; empty when the
    transfer moves PAGE alone).

    The tokens are named exactly one of two ways (setting both, or neither, is
    a ``ValueError``; there is no precedence between them):

    * ``hashes``: the chunk-hash chain of ``[0, end)``, ``CHUNK_HASH_BYTES``
      per complete chunk, ``end // chunk_tokens`` hashes in all, computed with
      the backend's `ChunkHasher`. The chain always starts at token 0: chunk
      hashes are chained, and ``start`` only selects which block ids the range
      uses. Only when `RuntimeCaps.caller_chunk_hashes` is True.
    * ``token_ids``: the token ids of at least ``[0, end)``.

    Construction checks what the request alone can say: the range, one token
    form, whole hashes, and ``len(token_ids) >= end``. The hash count depends on
    the backend's chunk size, so `validate` checks it; a backend calls it first
    in ``submit_save`` / ``submit_load``, and a mismatch is a ``ValueError``
    (a caller bug, like a partial chunk in `ChunkHasher.chain`), not
    ``SubmissionRefused``.

    PAGE ranges are chunk aligned; for a native transfer ``end`` is the
    sequence length at the checkpoint boundary. ``cache_salt`` is part of every
    object's identity (the prompt's media); it is not folded into the hashes.
    """

    block_ids: tuple[int, ...]
    start: int
    end: int
    token_ids: Sequence[int] | None = None
    hashes: bytes | None = None
    cache_salt: str = ""
    state_units: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid transfer range [{self.start}, {self.end})")
        if (self.token_ids is None) == (self.hashes is None):
            raise ValueError(
                "a transfer names its tokens by exactly one of token_ids or hashes"
            )
        if self.hashes is not None and len(self.hashes) % CHUNK_HASH_BYTES:
            raise ValueError(
                f"{len(self.hashes)} hash bytes is not a whole number of "
                f"{CHUNK_HASH_BYTES}-byte chunk hashes"
            )
        if self.token_ids is not None and len(self.token_ids) < self.end:
            raise ValueError(
                f"{len(self.token_ids)} token ids do not cover [0, {self.end})"
            )

    def validate(self, chunk_tokens: int) -> None:
        """Check the request against the backend's chunk size.

        Raises:
            ValueError: ``hashes`` is set and is not ``end // chunk_tokens``
                chunk hashes. A caller bug: nothing is sent.
        """

        if self.hashes is None:
            return
        chunks = len(self.hashes) // CHUNK_HASH_BYTES
        if chunks != self.end // chunk_tokens:
            raise ValueError(
                f"[0, {self.end}) has {self.end // chunk_tokens} complete "
                f"{chunk_tokens}-token chunks, got {chunks} chunk hashes"
            )


# ---------------------------------------------------------------------------
# Backend protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ChunkHasher(Protocol):
    """The chunk-hash chain a backend's server keys objects by.

    ``scheme`` is owned by the backend; ATOM treats it as opaque and compares
    it only for equality (e.g. against a frontend-computed hint). The backend
    checks it against its server at the handshake.
    """

    scheme: str
    chunk_tokens: int

    def chain(
        self, tokens: Sequence[int], start_chunk: int, prev: bytes | None
    ) -> bytes:
        """Hashes of the complete chunks in ``tokens``, chained on ``prev``.

        ``tokens`` starts at chunk ``start_chunk`` of the sequence; ``prev`` is
        the hash of chunk ``start_chunk - 1`` (None for chunk 0). Returns
        ``len(tokens) // chunk_tokens * CHUNK_HASH_BYTES`` bytes.

        Raises:
            ValueError: ``len(tokens)`` is not a multiple of ``chunk_tokens``.
                A partial chunk would chain differently from the server, so it
                is a caller bug, not something to hash.
        """


@runtime_checkable
class LookupTicket(Protocol):
    """One lookup, from submission until ``cleanup`` / ``end_session``.

    Two phases. Until ``acked()`` returns True the server holds no read lock
    for it. Once acked, the server may hold locks on hit chunks until they are
    released (`LookupBackend.release_locks`), consumed by a load, or expire
    with the server's read TTL.

    A ticket is stale once ``cleanup`` or ``end_session`` ran for its session:
    calling ``acked()``, ``poll_lookup`` or ``requery_lookup`` with it then is
    caller misuse, the behavior is undefined, and a backend may raise.
    """

    session: str
    # True when this submission sent the lookup; False when the session
    # already had one outstanding and this is that ticket.
    fresh: bool

    def acked(self) -> bool:
        """Non-blocking. False until the server acknowledged the lookup.

        Raises:
            Exception: The lookup failed before the server took it. No lock is
                held; ATOM does not retry it on this ticket.
        """


@runtime_checkable
class LookupBackend(Protocol):
    """The scheduler side. Sessions are ATOM's, globally unique per DP replica
    and request; a backend keeps per-session state (the salt, the ticket)
    until ``end_session``."""

    chunk_tokens: int
    # None: the backend takes no caller hashes.
    hasher: ChunkHasher | None
    static_caps: StaticCaps

    def submit_lookup(
        self,
        session: str,
        token_ids: Sequence[int],
        *,
        hashes: bytes | None = None,
        salt: str = "",
    ) -> LookupTicket:
        """Look up the longest stored prefix of ``token_ids``.

        Non-blocking when ``static_caps.async_lookup``. ATOM sends only
        prompts of at least one complete chunk. ``salt`` keys this session's
        lookups and lock releases until ``end_session``.

        Raises:
            SubmissionRefused: Nothing was sent.
        """

    def poll_lookup(self, ticket: LookupTicket) -> int | None:
        """The hit, in tokens (a whole number of chunks), or None while the
        server has not answered. Call only after ``ticket.acked()``. May be
        called again after it returned an answer (same answer).

        Raises:
            Exception: The status query failed. The server may hold locks; ATOM
                may `requery_lookup` and poll again, a bounded number of times.
        """

    def requery_lookup(self, ticket: LookupTicket) -> None:
        """Re-send the status query of an acked lookup whose poll raised."""

    def release_locks(
        self,
        session: str,
        token_ids: Sequence[int],
        start: int,
        end: int,
        *,
        hashes: bytes | None = None,
    ) -> None:
        """Release the read locks the session's lookup holds on ``[start, end)``.

        Only for ranges ATOM will not load. A load consumes the locks of its
        own range whether it succeeds or fails.
        """

    def cleanup(self, session: str) -> None:
        """Forget the session's ticket and answer. Locks are not touched."""

    def end_session(self, session: str) -> None:
        """The request is gone: drop everything kept for the session."""

    def stats(self) -> dict[str, Any]:
        """Cumulative counters for logs and metrics; free-form."""

    def close(self) -> None:
        """Release the connection."""


@runtime_checkable
class TransferHandle(Protocol):
    """One submitted save or load. Polled, never waited on.

    A handle may own an imported interprocess event; see the module docstring
    for why ATOM drops handles only on the forward thread.
    """

    def done(self) -> bool:
        """Non-blocking: whether the transfer reached a terminal state, i.e.
        the server will no longer read or write its blocks."""

    def ok(self) -> bool:
        """Read after ``done()``: whether it succeeded. A failed load is
        recomputed; a failed save only loses that save."""

    def take_completed_ranges(self) -> list[tuple[int, int]]:
        """Token ranges of a save the server has finished reading since the
        last call (empty unless `RuntimeCaps.reports_completed_ranges`)."""

    def releasable(self) -> bool:
        """Whether dropping this handle releases everything it owns.

        False while the handle is not terminal (``done()`` is False), whatever
        else holds it. Once terminal, True when the backend keeps no other
        reference to what it owns. `TransferBackend.close` drains every
        outstanding transfer, so after it every handle is terminal and, with
        nothing else holding it, releasable."""


@runtime_checkable
class TransferBackend(Protocol):
    """The worker side, one per rank. ``make_transfer`` has already connected
    and agreed ``chunk_tokens`` and ``runtime_caps`` with the server."""

    chunk_tokens: int
    runtime_caps: RuntimeCaps

    def register(self, layout: StoreLayout) -> None:
        """Register this rank's cache memory. Called once, before any transfer.

        The backend validates the layout (`StoreLayout.validate`) and checks
        that its server's placement of each group's objects is `kv_owner`.
        """

    def submit_save(
        self,
        session: str,
        request: TransferRequest,
        fence: Any,
        *,
        fence_recorded: bool = False,
    ) -> TransferHandle:
        """Store ``request``'s blocks once ``fence`` has completed.

        ``fence`` is an interprocess ``torch.cuda.Event`` recorded at the
        position the blocks are ready. With ``fence_recorded`` (only when
        `RuntimeCaps.accepts_recorded_fences`) ATOM records and reuses it
        itself; the backend must not record it again. ATOM submits saves only
        from owner ranks (`StoreLayout.submits`).

        Raises:
            ValueError: ``request`` breaks the protocol
                (`TransferRequest.validate` against ``chunk_tokens``, or
                `NativeStateSpec.expand_block_ids`): a caller bug, checked
                before anything is sent.
            SubmissionRefused: Nothing was sent; the save fails at once.
            Exception: Anything else means the server may have the request.
                ATOM keeps the blocks leased until its transfer deadline.
        """

    def submit_load(
        self,
        session: str,
        request: TransferRequest,
        fence: Any,
        *,
        fence_recorded: bool = False,
    ) -> TransferHandle:
        """Load into ``request``'s blocks once ``fence`` has completed.

        The load consumes the session's lookup locks on ``[start, end)``,
        whether it succeeds or fails. Exceptions as in ``submit_save``.
        """

    def stats(self) -> dict[str, Any]:
        """Cumulative counters for logs and metrics; free-form."""

    def close(self) -> None:
        """Drain what the backend holds, unregister and disconnect.

        Every handle this backend returned is terminal afterwards (``done()``
        True), and the backend keeps no reference to it, so each becomes
        `TransferHandle.releasable`. ATOM drains its own transfer thread
        first, so no submission races it.
        """


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchedulerContext:
    """What ``make_lookup`` gets.

    ``namespace(chunk_tokens)`` is ATOM's model/layout namespace for a chunk
    size; the backend calls it with the chunk size its objects are keyed
    under. ``tp_replicas`` / ``dcp_shards`` are the factors the workers will
    register (uniform across groups). ``native_state`` is set for a native
    layout.
    """

    config: ConfigView
    parallel: ParallelView
    namespace: Callable[[int], str]
    tp_replicas: int = 1
    dcp_shards: int = 1
    native_state: NativeStateSpec | None = None


@dataclass(frozen=True)
class WorkerContext:
    """What ``make_transfer`` gets; see `SchedulerContext`. The layout this
    rank registers next carries the same ``tp_replicas`` / ``dcp_shards`` in
    every group."""

    config: ConfigView
    parallel: ParallelView
    namespace: Callable[[int], str]
    tp_replicas: int = 1
    dcp_shards: int = 1
    native_state: NativeStateSpec | None = None


@dataclass(frozen=True)
class BackendSpec:
    """A backend's entry, what ``module:SPEC`` names.

    ``static_caps`` reads configuration only and may raise for configuration
    the backend cannot serve. ``make_lookup`` / ``make_transfer`` connect to
    the server and finish the handshake (chunk size, runtime capabilities).
    """

    name: str
    api_versions: tuple[tuple[int, int], ...]
    static_caps: Callable[[ConfigView], StaticCaps]
    make_lookup: Callable[[SchedulerContext], LookupBackend]
    make_transfer: Callable[[WorkerContext], TransferBackend]


__all__ = [
    "API_VERSIONS",
    "CHUNK_HASH_BYTES",
    "BackendSpec",
    "ChunkHasher",
    "ConfigView",
    "KernelGroup",
    "LookupBackend",
    "LookupTicket",
    "NativeStateSpec",
    "ParallelView",
    "RuntimeCaps",
    "SchedulerContext",
    "StaticCaps",
    "StoreLayout",
    "SubmissionRefused",
    "TransferBackend",
    "TransferHandle",
    "TransferRequest",
    "WorkerContext",
    "kv_owner",
    "kv_submitters",
    "negotiate_api_version",
    "validate_replication",
]
