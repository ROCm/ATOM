# SPDX-License-Identifier: MIT
"""Decode-side admission credits, held through the first scheduled forward."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.model_engine.capabilities import pcp_group_size_of

logger = logging.getLogger("atom")

_LIMITS = (
    "max_pending_kv_bytes",
    "max_pending_kv_fraction",
    "num_reserved_decode_tokens",
)
_RECEIVES_AHEAD = "num_receives_ahead"


def _fraction(name: str, value):
    if value is None:
        return None
    # NaN and infinities fail the range check too.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= 1
    ):
        raise ValueError(f"pd_admission.{name} must be in (0, 1]")
    return value


def _positive_int(name: str, value):
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"pd_admission.{name} must be a positive integer")
    return value


def num_receives_ahead_of(config) -> int:
    """Receives a decode instance may hold past `max_num_seqs`: the policy's
    `num_receives_ahead`, so that a slot that frees is refilled by a landed one.
    0 without the policy. The one parse of the option: `from_config` and the
    model runner's state pool both read it here, and it refuses a malformed
    `pd_admission` the same way `from_config` does."""
    options = (config.kv_transfer_config or {}).get("pd_admission", {})
    if not isinstance(options, dict):
        raise TypeError("pd_admission must be an object")
    if type(options.get("enabled", False)) is not bool:
        raise ValueError("pd_admission.enabled must be a boolean")
    if not options.get("enabled", False):
        return 0
    return _positive_int(_RECEIVES_AHEAD, options.get(_RECEIVES_AHEAD)) or 0


@dataclass
class PendingReceive:
    sequence: Any
    blocks: frozenset[int]
    ready: bool = False
    cancelled: bool = False
    # Landed while every slot runs: the one record of it, until a slot frees.
    is_waiting_for_slot: bool = False


@dataclass(frozen=True)
class ReceivePlan:
    """The destination range a PD receive writes: `block_table[offset:num_blocks]`."""

    offset: int
    num_blocks: int


class PdAdmissionController:
    """Credits never free KV or decide whether a remote writer is safe."""

    @classmethod
    def from_config(cls, config, connector, block_manager, *, first_decode_tokens):
        options = (config.kv_transfer_config or {}).get("pd_admission", {})
        # The type and enabled checks.
        num_receives_ahead = num_receives_ahead_of(config)
        if not options.get("enabled", False):
            return None
        unknown = options.keys() - {"enabled", _RECEIVES_AHEAD, *_LIMITS}
        if unknown:
            raise ValueError(f"Unknown pd_admission options: {sorted(unknown)}")
        if connector is None or not connector.supports_pd_admission:
            raise ValueError("pd_admission requires a Mooncake or MoRIIO consumer")
        if (
            config.pipeline_parallel_size != 1
            or config.decode_context_parallel_size != 1
            # Ulysses SP runs over the PCP group, so this also covers SP.
            or pcp_group_size_of(config) != 1
        ):
            raise ValueError("pd_admission requires D PP=1, DCP=1, PCP=1 and SP=1")
        # Credits are counted in pages, so the paged KV must be the only paged
        # pool. A per-request state class is a slot `can_allocate` admits.
        entry_bytes = [
            size
            for name, size in config.pool_entry_bytes.items()
            if not config.pool_entries_per_req.get(name)
        ]
        if len(entry_bytes) != 1 or entry_bytes[0] <= 0:
            raise ValueError("pd_admission requires a single paged KV pool layout")
        block_bytes = entry_bytes[0]
        limits = [name for name in _LIMITS if name in options]
        for name, value in options.items():
            if value is None:
                raise ValueError(f"pd_admission.{name} cannot be null; omit it")
        byte_limit = _positive_int(
            "max_pending_kv_bytes", options.get("max_pending_kv_bytes")
        )
        # Each limit is opt-in; the 0.15 byte budget applies only when none is set.
        fraction = _fraction(
            "max_pending_kv_fraction",
            options.get("max_pending_kv_fraction", None if limits else 0.15),
        )
        reserve_tokens = _positive_int(
            "num_reserved_decode_tokens", options.get("num_reserved_decode_tokens")
        )
        # Less admits a receive whose first decode then preempts.
        if reserve_tokens is not None and reserve_tokens < first_decode_tokens:
            raise ValueError(
                "pd_admission.num_reserved_decode_tokens must be at least the "
                f"{first_decode_tokens} tokens a P/D receive's first decode takes"
            )
        if num_receives_ahead and reserve_tokens is None:
            # Its pages would be the ones the running decodes grow into.
            raise ValueError(
                "pd_admission.num_receives_ahead requires num_reserved_decode_tokens"
            )
        if num_receives_ahead and getattr(connector, "is_offload", False):
            # A landed receive resolved as a tier load starts no pull behind it.
            raise ValueError(
                "pd_admission.num_receives_ahead cannot be combined with an offload tier"
            )
        if num_receives_ahead and getattr(connector, "is_moriio", False):
            # MoRIIO is not measured with receives ahead; refused until it is.
            raise ValueError(
                "pd_admission.num_receives_ahead is not supported with the MoRIIO connector"
            )
        if fraction is not None:
            if byte_limit is not None:
                raise ValueError("Set only one PD byte limit: bytes or fraction")
            byte_limit = max(1, int(config.num_kvcache_blocks * block_bytes * fraction))
        return cls(
            byte_limit,
            block_bytes,
            connector,
            block_manager,
            reserve_tokens=reserve_tokens,
            first_decode_tokens=first_decode_tokens,
            num_receives_ahead=num_receives_ahead,
        )

    def __init__(
        self,
        max_bytes,
        block_bytes,
        connector,
        block_manager,
        *,
        reserve_tokens=None,
        first_decode_tokens=0,
        num_receives_ahead=0,
    ):
        self.max_bytes = max_bytes
        self.block_bytes = block_bytes
        # The receive range is the connector's prefix-skip rule over the
        # allocator's destination table; neither is the scheduler's to know.
        self._connector = connector
        self._block_manager = block_manager
        # Decode tokens kept free for each admitted request to grow by, and
        # the fewest any request is given: what a first decode takes.
        self.reserve_tokens = reserve_tokens
        self.first_decode_tokens = first_decode_tokens
        # Receives that may run past `max_num_seqs` (see `num_receives_ahead`).
        self.num_receives_ahead = num_receives_ahead
        self.pending: dict[str, PendingReceive] = {}
        # Keys of the pending entries that hold a landed-waiting record.
        self._landed_waiting_keys: set[str] = set()
        self._block_refs: dict[int, int] = {}
        # Requests deferred, once per admission wait and limit, for the metrics
        # snapshot. `_deferred_by` holds the limits each waiting request hit.
        self.deferred = {"bytes": 0, "free_kv": 0}
        self._deferred_by: dict[str, set[str]] = {}
        logger.info(
            "PD admission enabled: pending_kv_bytes=%s per D rank, "
            "reserved_decode_tokens=%s per request, block_bytes=%d; credits held "
            "until first forward",
            max_bytes,
            reserve_tokens,
            block_bytes,
        )

    @property
    def pending_bytes(self):
        return len(self._block_refs) * self.block_bytes

    @property
    def pending_states(self) -> dict[str, int]:
        """Pending requests by state; a cancelled one drains whether or not ready."""
        states = dict.fromkeys(("receiving", "ready", "cancel_draining"), 0)
        for entry in self.pending.values():
            if entry.cancelled:
                states["cancel_draining"] += 1
            elif entry.ready:
                states["ready"] += 1
            else:
                states["receiving"] += 1
        return states

    def check(self, seq, probe, *, running) -> tuple[bool, ReceivePlan | None]:
        """Whether `seq` may allocate now, and the range a later `commit` charges.

        Takes no credit and publishes no receive; it only records a deferral.
        A caller that does not reach `commit` (allocation or detach declined)
        just drops the result. The plan is `None` when this is not a PD
        receive. `running` is the scheduler's running requests on this D rank.
        """
        num_blocks = self._block_manager.num_pool_blocks(len(seq))
        offset = self._connector.pd_receive_block_offset(
            seq, num_blocks, probe.num_cached_blocks
        )
        if offset is None:
            return True, None
        plan = ReceivePlan(offset, num_blocks)
        # The normal allocator still enforces the hard capacity and lookahead
        # checks past either soft limit.
        hit = []
        # With no pending receive, one request may pass the byte budget, so a
        # prompt larger than it is not starved.
        if self.pending and self.max_bytes is not None:
            # Every block from `offset` on is the receive's own: admission
            # lowered the hit to it (`Scheduler._lower_hbm_hit_for_receive`),
            # so no credit already held covers one.
            receive_blocks = num_blocks - offset
            if self.pending_bytes + receive_blocks * self.block_bytes > self.max_bytes:
                hit.append("bytes")
        # The reserve is growth room for every admitted request, including
        # those past their first batch and so no longer pending. Only an idle D
        # admits below it, so a request that alone exceeds it is not starved.
        if (self.pending or running) and self.reserve_tokens is not None:
            # What this request takes off the free list now: the prompt's share
            # of the allocator's demand, where a hit on a cached-but-free block
            # counts and one on a block another request holds does not. A P/D
            # receive takes the demand's draft lookahead only at its first
            # decode, which the reserve below covers.
            demand = probe.num_new_blocks - self._block_manager.draft_lookahead_blocks(
                len(seq)
            )
            reserve = self._growth_reserve(seq, num_blocks, running)
            if self._block_manager.kv.num_free - demand < reserve:
                hit.append("free_kv")
        if not hit:
            return True, plan
        # One deferral per admission wait and limit, however many passes it
        # takes; a repeated pass allocates nothing.
        key = str(seq.id)
        reasons = self._deferred_by.get(key)
        if reasons is None:
            reasons = self._deferred_by[key] = set()
        for reason in hit:
            if reason not in reasons:
                reasons.add(reason)
                self.deferred[reason] += 1
        return False, plan

    def _growth_reserve(self, seq, num_blocks, running) -> int:
        """Blocks `seq` and every admitted request need to grow by the reserve.

        An admitted request is pending or running, counted once: a ready one
        can already be RUNNING. A cancelled receive drains without decoding. A
        request parked for an offload tier or replay load is neither: it holds
        its blocks but counts only once it runs.
        """
        growing = {s.id: s for s in running}
        for entry in self.pending.values():
            if not entry.cancelled:
                growing.setdefault(entry.sequence.id, entry.sequence)
        # `seq` will hold just its prompt's `num_blocks`; `check` left its
        # draft lookahead to this reserve.
        reserve = self._growth_blocks(seq, num_blocks)
        for admitted in growing.values():
            reserve += self._growth_blocks(admitted, len(admitted.block_table))
        return reserve

    def _growth_blocks(self, seq, held: int) -> int:
        # Past the blocks `seq` holds, which can lead its length by a draft
        # lookahead already allocated or trail it by the block this step's
        # decode has yet to take. No more than it may still generate, but no
        # less than a first decode takes whatever is left.
        left = max(0, seq.max_tokens - seq.num_completion_tokens)
        tokens = max(min(self.reserve_tokens, left), self.first_decode_tokens)
        return max(0, self._block_manager.num_pool_blocks(len(seq) + tokens) - held)

    def commit(self, seq, plan: ReceivePlan) -> None:
        """Charge the range `check` approved, before the receive is published.

        That range is exact while `allocate` keeps the probe's hit and block
        count, which it does: a receive's hit is KV-only, so no per-request
        state gate moves it (`KVConnectorSchedulerBase.supplies_state`), and
        admission already lowered it to the prefix the receive keeps.
        """
        key = str(seq.id)
        if key in self.pending:
            raise RuntimeError(f"Duplicate PD admission for sequence {key}")
        self._deferred_by.pop(key, None)
        blocks = frozenset(seq.block_table[plan.offset : plan.num_blocks])
        self.pending[key] = PendingReceive(seq, blocks)
        for block in blocks:
            self._block_refs[block] = self._block_refs.get(block, 0) + 1

    def received(self, req_id):
        entry = self.pending.get(str(req_id))
        if entry is not None:
            entry.ready = True

    def mark_landed_waiting(self, seq) -> bool:
        """Record a landed receive that waits for a running slot, once. False if
        it has no landed pending entry (the caller keeps it as it was)."""
        entry = self.pending.get(str(seq.id))
        if entry is None or entry.sequence is not seq or not entry.ready:
            return False
        if entry.cancelled or entry.is_waiting_for_slot:
            return False
        entry.is_waiting_for_slot = True
        self._landed_waiting_keys.add(str(seq.id))
        return True

    def is_landed_waiting(self, seq) -> bool:
        entry = self.pending.get(str(seq.id))
        return bool(
            entry
            and entry.sequence is seq
            and entry.is_waiting_for_slot
            and not entry.cancelled
        )

    def take_landed_waiting(self, seq) -> bool:
        """Consume the landed-waiting record when the receive resumes or ends.
        A cancelled entry still holds it: an abort cancels before it takes."""
        entry = self.pending.get(str(seq.id))
        if not (entry and entry.sequence is seq and entry.is_waiting_for_slot):
            return False
        entry.is_waiting_for_slot = False
        self._landed_waiting_keys.discard(str(seq.id))
        return True

    def landed_waiting_ids(self) -> list[str]:
        # Empty without the option: the common tick costs no walk over pending.
        if not self._landed_waiting_keys:
            return []
        return [
            key
            for key in self._landed_waiting_keys
            if (entry := self.pending.get(key)) is not None
            and entry.is_waiting_for_slot
            and not entry.cancelled
        ]

    def cancel(self, seq):
        key = str(seq.id)
        # A request rejected while deferred never reaches `commit`.
        self._deferred_by.pop(key, None)
        entry = self.pending.get(key)
        if entry is not None and entry.sequence is seq:
            entry.cancelled = True

    def scheduled(self, sequences):
        # Runs on every batch, and most batches decode with nothing pending.
        if not self.pending:
            return
        for seq in sequences:
            entry = self.pending.get(str(seq.id))
            if entry is None:
                continue
            if not entry.ready or entry.cancelled:
                raise RuntimeError(f"Scheduled unfinished PD receive {seq.id}")
            self.release(seq)
            if not self.pending:
                return

    def release(self, seq):
        key = str(seq.id)
        self._deferred_by.pop(key, None)
        entry = self.pending.get(key)
        if entry is None or entry.sequence is not seq:
            return
        del self.pending[key]
        self._landed_waiting_keys.discard(key)
        for block in entry.blocks:
            refs = self._block_refs[block] - 1
            if refs:
                self._block_refs[block] = refs
            else:
                del self._block_refs[block]


def receives_remote_prefill(seq) -> bool:
    """A P/D decode request whose prompt was prefilled remotely: it carries
    the P/D `do_remote_prefill` key (cleared, not removed, once its receive is
    queued). A request without it (a local prefill fallback) is not one.
    Admitting one allocates and parks, and a landed one goes to its first
    decode: neither runs a prefill forward (a P/D consumer's
    `runs_no_prefill`)."""
    from atom.model_engine.sequence import SequenceStatus

    params = seq.kv_transfer_params or {}
    if "do_remote_prefill" not in params:
        return False
    return bool(params["do_remote_prefill"]) or (
        seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    )


def set_pd_admission_hooks(connector) -> None:
    """A P/D transport's scheduler-side admission hooks, by its role
    (`is_producer`): a prefill server walks past a head it cannot admit yet
    (`blocked_head_walk`); a decode instance (`kv_both` included) has its
    receives, which run no prefill forward here, admitted while the prefill
    delayer holds (`runs_no_prefill`)."""
    if connector.is_producer:
        connector.blocked_head_walk = BlockedHeadWalk()
    else:
        connector.runs_no_prefill = receives_remote_prefill
