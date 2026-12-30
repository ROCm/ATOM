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
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from atom.kv_transfer.disaggregation.types import ConnectorMetadata, KVConnectorOutput

if TYPE_CHECKING:
    from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
    from atom.model_engine.block_manager import JointBoundaryDecision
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
        and when the device has finished writing them. A transfer connector that
        needs exportable backing memory returns one with `transport_only = True`
        (yielding under `multi` to a pool-owning sub); other transfer and
        offload connectors return None. Asked once, before the pool is allocated.
        """
        return None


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
    # Which requests admitting runs no prefill forward on this engine (their
    # prompt's KV is computed elsewhere and received), so the scheduler admits
    # them while the prefill delayer holds prefill. None: every request
    # prefills here.
    runs_no_prefill: Callable[[Any], bool] | None = None
    # What lets admission walk past a waiting request it cannot admit yet and
    # admit those behind it. None: FIFO admission.
    blocked_head_walk: BlockedHeadWalk | None = None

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

    def num_concurrent_loads(self) -> int:
        """How many loads this connector's tier runs at once over all pipeline
        stages; 0 without a tier, or for one whose loads
        `num_requests_loading` cannot count."""
        return 0

    def num_requests_loading(self) -> int:
        """Requests admitted with a KV load from the tier that is not done on every
        stage yet: still to be dispatched, behind their hand-off prefill, or
        running. A load of a state image alone does not count."""
        return 0

    def will_load(
        self, seq: Any, num_hbm_tokens: int, joint: JointBoundaryDecision
    ) -> bool:
        """Whether `seq`, whose lookup asked for a load, would still load once
        admitted with `num_hbm_tokens` of HBM prefix and the joint boundary
        `joint`. Changes nothing. Asked only of a tier that counts its loads."""
        return True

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

    def take_aborted_waiting(self) -> list[Any]:
        """The requests this connector marked aborted in place since the last
        call; the scheduler finishes those still waiting at its tick's start."""
        return []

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

    def abort_advertised_send(self, seq: Any) -> bool:
        """An abort reached a finished request whose source a peer may read.

        Unlike `abort_send`, the addresses are already out, so a read may be
        running: a backend that can see its reads retires the claim through its
        own completion report once none runs. True only when this backend
        queued that retirement. The default keeps the claim.
        """
        return False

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
