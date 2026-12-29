# SPDX-License-Identifier: MIT
"""Decode-side admission credits, held through the first scheduled forward."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from weakref import WeakSet

import numpy as np

from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.model_engine.capabilities import pcp_group_size_of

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


class DecodeGrowthReserve:
    """Free KV a P/D receive must leave for the rows its rank holds for decode,
    and for itself, to grow by: `tokens` each, at most what a row may still
    generate, at least what a first decode takes. Without it their first decodes
    preempt one another, and a preempted receive drops the KV it received and
    prefills again on this rank. Admission asks it pass by pass (`begin_pass`)."""

    @classmethod
    def for_connector(
        cls, connector, block_manager, pd_admission, *, first_decode_tokens
    ):
        """The reserve of a rank whose connector receives P/D KV, by the hook
        that tells a receive (`set_pd_admission_hooks`), else None. Whether
        `pd_admission` is on or could be does not matter: only its option
        raises the reserve."""
        if connector is None or connector.runs_no_prefill is None:
            return None
        return cls(
            block_manager,
            tokens=(
                first_decode_tokens
                if pd_admission is None
                else pd_admission.reserve_tokens
            ),
            first_decode_tokens=first_decode_tokens,
            pd_admission=pd_admission,
        )

    def __init__(
        self,
        block_manager,
        *,
        tokens: int,
        first_decode_tokens: int,
        pd_admission: PdAdmissionController | None = None,
    ):
        self._block_manager = block_manager
        self._pd_admission = pd_admission
        self.tokens = tokens
        self.first_decode_tokens = first_decode_tokens
        # The receives admitted and, as `held_need` last saw them, still
        # waiting for their KV.
        self._receives: WeakSet = WeakSet()
        # Receives deferred without `pd_admission`, which counts its own.
        self.deferred = 0
        self._counted: WeakSet = WeakSet()

    def begin_pass(self, running, *, is_walk: bool = False) -> DecodeGrowthPass:
        """The reserve over one pass of admission. `running`: the rank's
        running rows. `is_walk`: the pass admits nothing."""
        return DecodeGrowthPass(self, running, is_walk=is_walk)

    def _grown_len(self, seq) -> int:
        """The length `seq` is kept room to reach."""
        # A landed receive's hand-off appends the tokens its first decode
        # verifies. Until that decode runs it is sized from its prompt, as
        # while it was parked, so landing does not move what it needs.
        length = seq.num_prompt_tokens if seq.is_first_decode else len(seq)
        left = seq.max_tokens - (length - seq.num_prompt_tokens)
        return length + max(min(self.tokens, left), self.first_decode_tokens)

    def need(self, seq, num_blocks: int) -> int:
        """Blocks `seq`, holding `num_blocks`, may still take to grow."""
        # It can hold more: a draft lookahead already allocated.
        grown = self._block_manager.num_pool_blocks(self._grown_len(seq))
        return max(grown - num_blocks, 0)

    def need_once_admitted(self, seq, *, with_lookahead: bool) -> int:
        """`need` of a request not allocated yet, past the blocks of its prompt
        and, `with_lookahead`, of the draft lookahead after it."""
        block_manager = self._block_manager
        length = len(seq) + (block_manager.draft_lookahead if with_lookahead else 0)
        return self.need(seq, block_manager.num_pool_blocks(length))

    def held_need(self, running) -> int:
        """`need` summed over the rows this rank holds for decode, `running` and
        the receives in flight, in one pool pass. A cancelled receive only
        drains."""
        from atom.model_engine.sequence import SequenceStatus

        receiving = SequenceStatus.WAITING_FOR_REMOTE_KVS
        receives = [s for s in self._receives if s.status == receiving]
        self._receives = WeakSet(receives)
        rows = [*running, *receives]
        grown = np.fromiter(map(self._grown_len, rows), np.int64, len(rows))
        held = np.fromiter((len(s.block_table) for s in rows), np.int64, len(rows))
        need = self._block_manager.num_pool_blocks_many(grown) - held
        return int(np.maximum(need, 0).sum())

    def leaves_room(self, seq, probe, held_need: int) -> bool:
        """Whether receive `seq` can take its blocks (`probe`, its fit) and leave
        itself and the held rows (`held_need`) room to grow."""
        # `probe` charged the draft lookahead too, which a receive takes only at
        # its first decode: part of its growth, not on top of it.
        own = self.need_once_admitted(seq, with_lookahead=True)
        return self._block_manager.has_room_past(probe, own + held_need)

    def note_receive(self, seq) -> None:
        """Receive `seq` is admitted: a held row until it runs."""
        self._receives.add(seq)

    def note_deferral(self, seq, probe) -> None:
        """Count a deferred receive, once: it waits until it is admitted, and a
        preempted one comes back as a local prefill."""
        if self._pd_admission is not None:
            # With the limits of its own it is over.
            self._pd_admission.check(seq, probe, leaves_decode_room=False)
        elif seq not in self._counted:
            self._counted.add(seq)
            self.deferred += 1


class DecodeGrowthPass:
    """`DecodeGrowthReserve` over one pass of admission, Phase 2's or a walk's.
    Asked about every request before it is admitted, it knows the rows a later
    receive of the pass must leave room for without being told."""

    def __init__(self, reserve: DecodeGrowthReserve, running, *, is_walk: bool):
        self._reserve = reserve
        self._running = running
        self._is_walk = is_walk
        # Blocks the held rows may still take, those admitted in this pass
        # among them. Summed at its first request: most passes have none.
        self._held_need: int | None = None

    def admits(self, seq, probe, *, needs_remote_load: bool, is_idle: bool) -> bool:
        """Whether `seq` may be admitted; if so it is a held row from here on.
        Only a receive can be refused, and not on an idle rank, where waiting
        would free nothing. `probe`: its fit, None if it holds its blocks and
        so is a held row already."""
        if probe is None:
            return True
        reserve = self._reserve
        if self._held_need is None:
            self._held_need = reserve.held_need(self._running)
        if (
            needs_remote_load
            and not is_idle
            and not reserve.leaves_room(seq, probe, self._held_need)
        ):
            if not self._is_walk:
                reserve.note_deferral(seq, probe)
            return False
        self._held_need += reserve.need_once_admitted(
            seq, with_lookahead=not needs_remote_load
        )
        if needs_remote_load and not self._is_walk:
            reserve.note_receive(seq)
        return True


class PdAdmissionController:
    """Credits never free KV or decide whether a remote writer is safe."""

    @classmethod
    def from_config(cls, config, connector, block_manager, *, first_decode_tokens):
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
            raise ValueError("pd_admission requires a Mooncake consumer")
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
        for name in limits:
            if options[name] is None:
                raise ValueError(f"pd_admission.{name} cannot be null; omit it")
        byte_limit = _positive_int(
            "max_pending_kv_bytes", options.get("max_pending_kv_bytes")
        )
        # The byte budget is opt-in: 0.15 only when no limit is set. The decode
        # reserve is always kept; its option only raises it.
        fraction = _fraction(
            "max_pending_kv_fraction",
            options.get("max_pending_kv_fraction", None if limits else 0.15),
        )
        reserve_tokens = _positive_int(
            "num_reserved_decode_tokens",
            options.get("num_reserved_decode_tokens", first_decode_tokens),
        )
        # Less admits a receive whose first decode then preempts.
        if reserve_tokens < first_decode_tokens:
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
        )

    def __init__(
        self,
        max_bytes,
        block_bytes,
        connector,
        block_manager,
        *,
        reserve_tokens=None,
    ):
        self.max_bytes = max_bytes
        self.block_bytes = block_bytes
        # The receive range is the connector's prefix-skip rule over the
        # allocator's destination table; neither is the scheduler's to know.
        self._connector = connector
        self._block_manager = block_manager
        # The scheduler's `DecodeGrowthReserve.tokens`.
        self.reserve_tokens = reserve_tokens
        self.pending: dict[str, PendingReceive] = {}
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

    def check(
        self, seq, probe, *, leaves_decode_room: bool = True
    ) -> tuple[bool, ReceivePlan | None]:
        """Whether `seq` may allocate now, and the range a later `commit` charges.

        Takes no credit and publishes no receive; it only records a deferral.
        A caller that does not reach `commit` (allocation or detach declined)
        just drops the result. The plan is `None` when this is not a PD
        receive. `leaves_decode_room`: False where the decode reserve already
        refused `seq`, to count it here (`DecodeGrowthReserve.note_deferral`).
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
        if not leaves_decode_room:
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
