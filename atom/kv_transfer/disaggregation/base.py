# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""
Abstract base classes for KV cache connectors.

These interfaces decouple the engine from any specific transfer backend
(e.g. MoRIIO/RDMA, NCCL P2P).  Concrete implementations live in
separate modules and are registered via :class:`KVConnectorFactory`.

Two roles are defined:

- **Worker-side** (:class:`KVConnectorBase`): runs inside each TP rank,
  handles RDMA / network I/O, and reports transfer completion.
- **Scheduler-side** (:class:`KVConnectorSchedulerBase`): runs in the
  scheduler process, manages transfer lifecycle and metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from atom.kv_transfer.disaggregation.types import ConnectorMetadata, KVConnectorOutput

if TYPE_CHECKING:
    from atom.model_engine.kv_block_pool import KVBlockPool, KVPoolMemory


class KVConnectorBase(ABC):
    """Worker-side KV connector interface (one instance per TP rank)."""

    is_producer: bool

    def set_forward_stream(self, stream: Any) -> None:
        """The stream the model runner is about to run a forward on; only
        `RapidServeModelRunner` reports one, per forward. Only a connector that
        stages transfers on it (the Mooncake Store) keeps it."""

    @classmethod
    def kv_budget_reserve_bytes(cls, config: Any) -> int:
        """GPU bytes this backend allocates once the KV cache is sized.

        The model runner holds them back from the KV cache budget (see
        :meth:`KVConnectorFactory.kv_budget_reserve_bytes`). It asks before
        any connector is built, so the answer comes from ``config`` alone.
        Backends that allocate nothing in ``register_kv_caches`` keep 0.
        """
        return 0

    @abstractmethod
    def register_kv_caches(
        self,
        kv_caches: dict[str, Any],
        transfer_tensors: Any = None,
        num_blocks: int | None = None,
    ) -> None:
        """Register local KV cache tensors for remote access.

        Called once after model loading and KV cache allocation. ``num_blocks``
        is the scheduler-visible block count (used by the offload connector to
        byte-slice MLA's token-major latent cache); connectors that don't need
        it may ignore it.
        """
        ...

    @abstractmethod
    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        """Initiate async KV loads for pending receive requests.

        Called by the worker each engine step.
        """
        ...

    @abstractmethod
    def get_finished(self) -> tuple[set, set] | KVConnectorOutput:
        """Return transfer completion status.

        Older connectors may return ``(done_sending, done_recving)``. Connectors
        that need richer semantics can return :class:`KVConnectorOutput`.

        Called by the worker each engine step to report transfer status.
        """
        ...

    def publish_prefill_chunks(self, batch: Any) -> None:
        """Publish completed prefill chunks; no-op without chunked P/D transfer."""

    def note_state_stages(self, stages: dict) -> None:
        """The runner just copied these (live slot, transfer slot) pairs on this
        stream. Only handed to a connector with state transfer slots."""
        raise NotImplementedError(
            f"{type(self).__name__} has no state transfer slots to stage into"
        )

    def get_finished_recv_blocks(self) -> list[int]:
        """Return block IDs from recently completed receives for GPU memory fence.

        RDMA writes to HBM may not be immediately visible to GPU compute
        kernels. Connectors using RDMA should override this to return
        blocks that need a GPU-side read-write cycle to ensure coherence.
        """
        return []

    def kv_pool_memory(self, config: Any, rank: int) -> KVPoolMemory | None:
        """Provide the paged KV pool's memory, or None to leave it to the runner.

        A connector that takes the pool over (`atom/kv_transfer/pool`) returns a
        `KVPoolMemory`: where the bytes come from, how they divide into blocks
        and when the device has finished writing them. Asked once, before the
        pool is allocated. Transfer and offload connectors keep None.
        """
        return None

    def connect_peers(self, peers: Any) -> int:
        """Warm the transfer paths to other servers' KV endpoints in the
        background (a P/D connector's); how many it started. None here."""
        return 0


class KVConnectorSchedulerBase(ABC):
    """Scheduler-side KV connector interface.

    Every backend implements the retention hooks explicitly, including no-ops
    for lifecycle events it does not own.
    """

    is_offload = False
    # True only when `cancel_undispatched_load` can return True; the engine
    # skips the call for an aborted in-flight load unless this is True.
    cancels_undispatched_loads = False
    is_producer: bool

    # Offload-tier hooks the scheduler reads from any connector; one without a
    # tier keeps these defaults.
    chunk_size: int = 0
    lowers_hbm_hit_to_chunk: bool = False
    supports_early_load: bool = False
    # Whether some loads of a connector that is no offload tier resume a
    # suffix prefill when they end, decided per request by
    # `resumes_prefill_after_load` (a P/D consumer's store resume).
    store_resumes: bool = False
    # Whether this connector serves a parallel switch's evacuated requests'
    # KV to the decode that carries them on (a Mooncake consumer's,
    # ATOM_PD_EVACUATE_PULL): its sent reports then free blocks too.
    serves_evacuated: bool = False

    def evacuated_pinned(self) -> int:
        """Evacuated requests whose KV still waits for its pull."""
        return 0

    # Whether this connector holds both a P/D producer's sources and an
    # offload tier's saves of them (a `multi` P with a Store): a retiring P
    # then keeps serving the sources whose save has not finished
    # (`Scheduler.publish_source_saves`).
    tracks_store_saves: bool = False

    def offload_holds(self, seq: Any) -> bool:
        """Whether an offload tier still saves ``seq``'s blocks."""
        return bool(self.is_offload and self.should_defer_free(seq))

    def store_confirmed(self, seq: Any) -> bool | None:
        """Whether an offload tier confirmed the Store holds all of ``seq``'s
        full prompt chunks; None if this connector cannot tell."""
        return None

    def source_claims(self, seq: Any) -> bool:
        """Whether a P/D producer still serves ``seq``'s blocks to a decode."""
        return bool(not self.is_offload and self.should_defer_free(seq))

    def drop_queued_saves(self, seqs: Any) -> int:
        """Save no more of ``seqs``: their saves not dispatched yet are
        dropped (an offload tier's); how many."""
        return 0

    def pending_work_summary(self) -> dict:
        """What this connector's pending work is, for a log line: counts
        (ints) and, for P/D sends awaiting their pull, ``pull_reqs`` (the
        request ids). Merged across a MultiConnector's members."""
        return {}

    def set_store_saved(self, transfer_ids: Any) -> None:
        """The P/D sources whose Store save finished (all of their chunks a
        retiring P may give up, the decode loading them from the Store)."""

    def resumes_prefill_after_load(self, seq: Any) -> bool:
        """Whether `seq`'s pending load resumes its prefill when it ends (the
        scheduler's offload-wake path) rather than its first decode. Read only
        while `store_resumes`; an offload tier's every load does."""
        return False

    def source_retired(self, host: str, handshake_port: int, seqs: Any = ()) -> dict:
        """A P/D producer retired: the receives of ``seqs`` that have not
        asked it yet prefill locally (a Mooncake consumer's). Ids of those
        (``resumed``) and of the ones still pulling (``pulling``)."""
        return {"resumed": [], "pulling": []}

    def take_refused_receive(self, seq: Any) -> bool:
        """Whether `seq`'s failed receive was refused by a retired producer,
        so it prefills locally instead of aborting (a Mooncake consumer's)."""
        return False

    def lookup_ready(self, seq: Any) -> bool:
        """Whether `seq`'s tier answer can be consumed without a round trip."""
        return False

    def lookup_pending(self, seq: Any) -> bool:
        """Whether admission should pass over `seq` for its in-flight tier
        lookup; the first call starts the request's defer window."""
        return False

    def lookup_would_defer(self, seq: Any) -> bool:
        """`lookup_pending` without starting the window, for probes."""
        return False

    def hbm_hit_chunk(self, seq: Any) -> int:
        """The chunk grid a store resume of `seq` loads in, 0 when none."""
        return 0

    def held_tier_hit(self, seq: Any) -> int:
        """The tier hit armed for `seq`'s coming load, 0 when none."""
        return 0

    def cancel_pending_load(self, seq: Any) -> None:
        """Forget the load armed for `seq`."""

    def cancel_undispatched_load(self, seq: Any) -> bool:
        """Cancel a parked load only if no worker owns its destination.

        False preserves the existing terminal-report cleanup contract.
        """
        return False

    def cancel_preadmission(self, seq: Any) -> None:
        """Take back an admission the scheduler withdraws before any dispatch;
        by default that is cancelling the pending load."""
        self.cancel_pending_load(seq)

    def close(self) -> None:
        """Release threads or sockets the connector holds at engine shutdown."""

    supports_pd_admission = False

    def stage_state_for_send(self, seq: Any, src_slot: int, dst_slot: int) -> None:
        """Have the workers copy a finished request's state into its transfer
        slot before its push. Only asked when transfer slots were sized."""
        raise NotImplementedError(
            f"{type(self).__name__} has no state transfer slots to stage into"
        )

    def pd_receive_block_offset(
        self, seq: Any, num_blocks: int, num_cached_blocks: int
    ) -> int | None:
        """First destination block for this PD load; None for other loads."""
        return None

    def supplies_state(self, seq: Any) -> bool:
        """Whether this connector writes `seq`'s per-request state whole into
        its slot, so admission resumes none of this node's own."""
        return False

    @abstractmethod
    def get_num_new_matched_tokens(self, seq: Any) -> tuple[int, bool]:
        """Check if *seq* needs remote KV prefill.

        Returns:
            ``(num_tokens, needs_async_load)``
        """
        ...

    @abstractmethod
    def build_connector_meta(self) -> ConnectorMetadata:
        """Build a metadata snapshot of pending transfer requests."""
        ...

    @abstractmethod
    def update_state_after_alloc(self, seq: Any) -> None:
        """Update internal state after the scheduler allocates blocks."""
        ...

    def make_block_pool(
        self,
        config: Any,
        num_blocks: int,
        *,
        on_evict: Any = None,
        on_remap: Any = None,
        cache_policy: str = "lru",
        protected_ratio: float = 0.5,
        reserve_null_block: bool = False,
    ) -> KVBlockPool | None:
        """Provide the scheduler's block pool, or None for ATOM's own.

        The counterpart of `KVConnectorBase.kv_pool_memory`: a `KVBlockPool`
        deciding which block a request gets and what is evicted, over memory
        the worker side provided. Asked once, while `BlockManager` is built.
        """
        return None

    def process_pd_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        """Preserve completions unless the backend consumes chunked P/D metadata."""
        return output

    def admission_ready(self, seq: Any) -> bool:
        """Whether the scheduler may allocate this request and start prefill."""
        return True

    def drop_cached_kv(self) -> bool:
        """Forget KV computed with weights that are about to change.

        True if nothing this connector holds can be found afterwards. A
        connector that only moves a request's KV between engines keeps none
        past the request. An offload tier keeps KV for later requests; until it
        can drop its store it answers False, and the engine refuses the weight
        change rather than serve old-weight KV from it.
        """
        return not self.is_offload

    def abort_send(self, seq: Any) -> None:
        """Retire an unsent abort; streaming senders must wait for reader drain."""
        self.send_finished(seq.id)

    @abstractmethod
    def request_finished(self, seq: Any) -> None:
        """Populate KV transfer output metadata when a request completes."""
        ...

    @abstractmethod
    def should_defer_free(self, seq: Any) -> bool:
        """Whether this connector still owns the request's source blocks.

        A pure predicate used for preemption and final block release. Producers
        retain advertised blocks until their send claim is retired.
        """
        ...

    @abstractmethod
    def send_finished(self, req_id: Any) -> None:
        """Retire a P/D send claim; explicit no-op for backends without sends."""
        ...

    @abstractmethod
    def source_blocks_released(self, seq: Any) -> None:
        """The scheduler has returned this request's source blocks to the pool.

        The terminal half of `request_finished` for a connector that deferred
        the free: at `request_finished` time `should_defer_free` is still True,
        so any state whose lifetime is the *blocks* rather than the *request*
        cannot be dropped yet. This is the call that says it can.

        Deliberately not `request_finished` called a second time: that one also
        takes the P/D send claim, and re-invoking it would re-arm the very claim
        the release just cleared. Backends without block-lifetime cleanup
        implement an explicit no-op.
        """
        ...
