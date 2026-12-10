# SPDX-License-Identifier: MIT
"""Decode-side admission credits, held through the first scheduled forward."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from atom.model_engine.capabilities import pcp_group_size_of
from atom.model_ops.attentions.pool_layout.sub_pool_spec import PAGED_CLASS

logger = logging.getLogger("atom")

_LIMITS = (
    "max_pending_kv_bytes",
    "max_pending_kv_fraction",
    "num_reserved_decode_tokens",
)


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


@dataclass
class PendingReceive:
    sequence: Any
    blocks: frozenset[int]
    ready: bool = False
    cancelled: bool = False


@dataclass(frozen=True)
class ReceivePlan:
    """The destination range a PD receive writes: `block_table[offset:num_blocks]`."""

    offset: int
    num_blocks: int


class PdAdmissionController:
    """Credits never free KV or decide whether a remote writer is safe."""

    @classmethod
    def from_config(
        cls,
        config,
        connector,
        block_manager,
        *,
        first_decode_tokens,
        decode_reach_tokens=0,
    ):
        options = (config.kv_transfer_config or {}).get("pd_admission", {})
        if not isinstance(options, dict):
            raise TypeError("pd_admission must be an object")
        if type(options.get("enabled", False)) is not bool:
            raise ValueError("pd_admission.enabled must be a boolean")
        if not options.get("enabled", False):
            return None
        unknown = options.keys() - {"enabled", *_LIMITS}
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
        # Credits are counted in pages. Every other entry class (per-request
        # state slots, checkpoint images) is a fixed carve-out no receive
        # writes a page of: `can_allocate` refuses a request with no free state
        # slot before admission is asked, so it holds nothing on D.
        entry_bytes = dict(config.pool_entry_bytes)
        block_bytes = entry_bytes.pop(PAGED_CLASS, 0)
        if block_bytes <= 0:
            raise ValueError("pd_admission requires a paged KV pool")
        # The receive range is pages past the local hit only when the
        # connector moves the state whole into the request's slot.
        if entry_bytes and not getattr(connector, "receives_suffix_and_state", False):
            raise ValueError(
                "pd_admission with per-request state requires a consumer that "
                "receives the state whole (MoRIIO)"
            )
        limits = [name for name in _LIMITS if name in options]
        for name in limits:
            if options[name] is None:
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
            decode_reach_tokens=decode_reach_tokens,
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
        decode_reach_tokens=0,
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
        # How far one decode step writes past a request's length: its verify
        # window, or the draft's lookahead if that is longer (k + 1 for DSpark
        # k). A request's last step still writes it past its last token.
        self.decode_reach_tokens = decode_reach_tokens
        self.pending: dict[str, PendingReceive] = {}
        self._block_refs: dict[int, int] = {}
        # Requests deferred, once per admission wait and limit, for the metrics
        # snapshot. `_deferred_by` holds the limits each waiting request hit.
        self.deferred = {"bytes": 0, "free_kv": 0}
        self._deferred_by: dict[str, set[str]] = {}
        logger.info(
            "PD admission enabled: pending_kv_bytes=%s per D rank, "
            "reserved_decode_tokens=%s per request, decode_reach_tokens=%d, "
            "block_bytes=%d; credits held until first forward",
            max_bytes,
            reserve_tokens,
            decode_reach_tokens,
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
            receive_blocks = num_blocks - offset - self._charged_hits(probe, offset)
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
        # decode has yet to take. The reserve is a rolling window that already
        # covers each step's reach (it is at least a first decode). No more
        # than it may still generate plus the reach its last step writes past
        # that, but no less than a first decode takes whatever is left.
        left = max(0, seq.max_tokens - seq.num_completion_tokens)
        tokens = max(
            min(self.reserve_tokens, left + self.decode_reach_tokens),
            self.first_decode_tokens,
        )
        return max(0, self._block_manager.num_pool_blocks(len(seq) + tokens) - held)

    def _charged_hits(self, probe, offset: int) -> int:
        """Prefix hits inside the receive range that pending credits already hold.

        Only a full transfer (offset 0) over a local hit writes into hit
        blocks; fresh and cached-but-free blocks hold no credit.
        """
        lookup = self._block_manager.kv.lookup
        return sum(
            lookup(h) in self._block_refs
            for h in probe.block_hashes[offset : probe.num_cached_blocks]
        )

    def commit(self, seq, plan: ReceivePlan) -> None:
        """Charge the receive range, before the receive is published.

        After `allocate`, which may keep less of the probe's hit than `check`
        saw (a disowned prefix), so the range is re-measured from the hit the
        request kept: the one the connector publishes.
        """
        key = str(seq.id)
        if key in self.pending:
            raise RuntimeError(f"Duplicate PD admission for sequence {key}")
        self._deferred_by.pop(key, None)
        if self._connector is not None:
            kept = seq.num_cached_tokens // self._block_manager.hash_block_size
            offset = self._connector.pd_receive_block_offset(seq, plan.num_blocks, kept)
            if offset is not None:
                plan = ReceivePlan(offset, plan.num_blocks)
        blocks = frozenset(seq.block_table[plan.offset : plan.num_blocks])
        self.pending[key] = PendingReceive(seq, blocks)
        for block in blocks:
            self._block_refs[block] = self._block_refs.get(block, 0) + 1

    def received(self, req_id):
        entry = self.pending.get(str(req_id))
        if entry is not None:
            entry.ready = True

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
        for block in entry.blocks:
            refs = self._block_refs[block] - 1
            if refs:
                self._block_refs[block] = refs
            else:
                del self._block_refs[block]
