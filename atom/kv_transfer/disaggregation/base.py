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

from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    LoadLanes,
)

if TYPE_CHECKING:
    from atom.model_engine.kv_block_pool import KVBlockPool, KVPoolMemory


def connector_runs_after_forward(connector: Any) -> bool:
    """Whether ``connector``'s ``after_forward`` does work behind the forward's
    KV writes (an lmcache_mp same-step save fenced on the forward's stream,
    `ModelRunner._kv_after_forward`): a connector that only passes the hook on
    (`MultiConnector`, the offload shell) answers for what it passes it to
    (``runs_after_forward``); any other connector by having the hook at all.
    None (no connector) runs nothing."""
    if not callable(getattr(connector, "after_forward", None)):
        return False
    answer = getattr(connector, "runs_after_forward", None)
    return bool(answer()) if callable(answer) else True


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

    @classmethod
    def allocate_kv_pool(cls, config: Any, nbytes: int, device: Any) -> Any:
        """A zeroed uint8 tensor of ``nbytes`` to back the paged KV pool, or None.

        For a backend whose peer maps this rank's KV cache, so the pool must
        live in exportable memory. Asked before any connector is built (see
        :meth:`KVConnectorFactory.allocate_kv_pool`); None, the default, lets
        the model runner allocate it.
        """
        return None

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
    # Whether a producer's first token may be filled into
    # `Sequence.kv_transfer_params_output` after `request_finished`: that dict is
    # the one place this connector puts it (`model_engine.first_tokens`).
    takes_first_token_late: bool = False
    # A tier holding what HBM evicted rather than a copy of it is asked only
    # past the HBM hit, which the scheduler then probes before every lookup
    # (`Sequence.offload_hbm_probe_tokens`).
    needs_hbm_probe_before_lookup: bool = False

    # Offload-tier hooks the scheduler reads from any connector; one without a
    # tier keeps these defaults.
    chunk_size: int = 0
    lowers_hbm_hit_to_chunk: bool = False
    supports_early_load: bool = False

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

    def load_lanes(self) -> LoadLanes | None:
        """The load lanes of this connector's offload tier and the requests
        holding one, or None: no tier, or one whose lanes the scheduler cannot
        count (a P/D receive, a server that queues its own loads). The
        scheduler bounds the loads it parks by them
        (`Scheduler._parked_load_limit`); with None, by its seats alone."""
        return None

    def bind_parked_load_limit(self, limit: int) -> None:
        """The bound on parked loads the scheduler derived from `load_lanes`,
        for this connector's statistics; never asked where those are None."""

    def load_takes_lane(self, seq: Any, num_hbm_tokens: int, joint: Any = None) -> bool:
        """Whether admitting `seq` with `num_hbm_tokens` of HBM prefix (and
        `joint`, the joint boundary `record_allocation` would commit) would
        have the load its lookup armed hold one of `load_lanes`, decided as
        after `allocate` and changing nothing. Asked only while every lane is
        held; True by default, so a tier that cannot tell gates every load its
        lookup armed."""
        return True

    def close(self) -> None:
        """Release threads or sockets the connector holds at engine shutdown."""

    # A consumer may opt in when it supplies its real receive write range and
    # reports a terminal only after remote writes can no longer touch the KV.
    # Admission credits do not replace the connector's PAGE/STATE ownership.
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

    def receive_rewrites_prefix(self, seq: Any) -> bool:
        """Whether `seq` waits for a P/D receive that writes its whole block
        table, the blocks of a prefix this engine already holds included.

        Asked before allocation. `BlockManager` then gives the request no
        prefix hit in a pool other pools read (`KVBlockPool.
        read_by_other_pools`): the receive would rewrite published blocks under
        a reader no stream of this process orders it against.
        """
        return False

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

    def deferring_legs(self, seq: Any) -> tuple[str, ...]:
        """Legs of this connector still holding `seq`'s blocks, for metrics:
        "save" for an offload tier, "send" for a P/D producer."""
        if not self.should_defer_free(seq):
            return ()
        if self.is_offload:
            return ("save",)
        return ("send",) if getattr(self, "is_producer", False) else ()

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
