# SPDX-License-Identifier: MIT
"""Scheduler-side bookkeeping for the state-cache offload tier.

One thing lives here and it touches no device: the set of hashes believed to be
in LMCache, plus the loads offered against them. The bytes and the transfers are
the worker's business (`kv_transfer/offload/hybrid/kimi_k3/state_tier.py`).

The set is in memory and never persisted: `LocalDiskBackend.__init__` starts
from an empty dict and never scans its directory, so an index recovered from
disk would be a pure false-positive generator. Index and bytes share one server
lifetime.
"""

import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, replace
from math import inf
from time import monotonic

from atom.utils import envs

logger = logging.getLogger("atom")

#: Seconds a confirmed image is trusted per GiB of LMCache pool: a quarter of
#: the time the pool takes to turn over at 1 GiB/s of new stores.
_TIER_VERIFIED_S_PER_GIB = 0.25
#: Well above a touch round trip.
_TIER_VERIFIED_MIN_S = 5.0
_TIER_VERIFIED_MAX_S = 60.0

#: A hash voted on every scheduling pass is touched at most this often.
_TIER_TOUCH_INTERVAL_S = 0.5


#: Images whose resume count `StateOffloadIndex` keeps for `is_shared`.
_USES_CAP = 1 << 14

#: Images `StateOffloadIndex.queue_retirement` holds at once.
_RETIRE_QUEUE_CAP = 1 << 13


class StateOffloadIndex:
    """What is believed to be in LMCache, and what is being fetched back.

    `hashes` answers the membership half of the tier's vote. It is deliberately
    optimistic: LMCache's own LRU can drop bytes at any time, so a hash here
    means "was stored once", never "is still there". The false positive costs
    one lookup and a park/unpark, and is handled by the `failed_loading` path
    (`fail_load` -> `forget`).

    With a `verified_for_s` window, every voted hit is also touched: the worker
    refreshes the image in LMCache's LRU, as a KV lookup does for its chunks,
    and reports whether it was still there (`apply_touch_verdict`).
    """

    def __init__(
        self,
        *,
        can_store: bool = True,
        can_load: bool = True,
        max_cpu_entries: int | None = None,
        verified_for_s: float | None = None,
    ) -> None:
        # The two legs are separately granted. A `kv_producer` role saves and
        # never loads, a `kv_consumer` loads and never saves, and offering a
        # load the worker will not serve parks the request that took it.
        self.can_store = bool(can_store)
        self.can_load = bool(can_load)
        # The optimistic membership index (see the class docstring). It only
        # grows on `note_stored` and shrinks on `forget` (a failed load), so a
        # long-lived server that stored many distinct prefixes would grow it
        # without bound. Cap it: `hashes` stays a plain set -- membership stays
        # O(1) and every caller/test keeps `in` / `len` / `== set()` /
        # `discard` -- and `_hash_lru` records insertion order beside it purely
        # so the oldest hash can be dropped on overflow. The two move in
        # lockstep (every add and every forget touches both), so `_hash_lru`
        # never diverges in length from `hashes`. Dropping the oldest hash is
        # safe for the same reason the index is optimistic: a false "not stored"
        # only costs one recompute, never wrong output.
        self.hashes: set[int] = set()
        self._hash_lru: OrderedDict[int, None] = OrderedDict()
        # ~1M hashes -> a few tens of MB: the leak bound when no codec bound
        # is known.
        self._hash_cap = 1 << 20
        if max_cpu_entries is not None and max_cpu_entries > 0:
            margin = max(16, max_cpu_entries // 32)
            self._hash_cap = max(1, min(self._hash_cap, max_cpu_entries - margin))
        self.hashes_evicted = 0
        # Resumes per image, HBM restores (`on_restore`) and landed tier loads
        # together, whether or not the tier holds it yet: one resumed by more
        # than one request is a shared prefix and is never demoted as
        # superseded. Bounded, oldest use dropped first.
        self._uses: OrderedDict[int, int] = OrderedDict()
        # hash -> the image its storing request resumed from (bounded by
        # `_hash_cap` plus in-flight stores: trimmed with the hash).
        self._parent: dict[int, int] = {}
        self.superseded_demoted = 0
        self.superseded_rewarmed = 0
        # Demoted and not used since (`_undemote`); demotes not yet handed to
        # the connector, oldest first; demoted images in use again whose
        # demote already went out, to move back in the codec.
        self._demoted: set[int] = set()
        self._demote_wanted: dict[int, None] = {}
        self._rewarm_wanted: set[int] = set()
        # Superseded images are retired only on a capped (LMCache) tier, whose
        # codec evicts in this index's order. The Mooncake Store evicts on its
        # own and has its own policy (`SupersededImages`).
        self.retires_superseded = max_cpu_entries is not None and max_cpu_entries > 0
        # Images a per-path cap (`ATOM_STATE_CHECKPOINTS_PER_PATH`) put past
        # its limit, oldest first, each retired by the next store that lands
        # (`next_retirement`), and the image each store in flight retires,
        # keyed by `(prefix_hash, generation)` (`take_retirement`). Bounded;
        # an image dropped from either is just kept.
        self._retire_queue: OrderedDict[int, None] = OrderedDict()
        self._retiring: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.path_cap_queued = 0
        self.path_cap_retired = 0
        # req_id -> hash, for loads offered and not yet settled. Keyed by
        # request because that is what comes back, on the same
        # `finished_loading`/`failed_loading` channel a KV load uses.
        self.pending_loads: dict = {}
        self.loads_attempted = 0
        self.loads_completed = 0
        self.loads_failed = 0
        # Store-side counters. Until this commit the only store-side signal was
        # `indexed` growing, which is why a shell that refused every store
        # (`enqueue_state_stores` never forwarded) looked identical to a tier
        # with nothing to do -- 94 refusals produced one warning line and no
        # number anywhere. `stores_refused` is the probe that would have said
        # so on the first pass, and it is deliberately apart from
        # `stores_failed`: refused means nobody tried, failed means the worker
        # tried and could not.
        self.stores_attempted = 0
        self.stores_completed = 0
        self.stores_failed = 0
        self.stores_refused = 0
        # Stores that reported success after the stale reclaimer had already
        # taken their source units back. Not counted as completed: nothing can
        # say the worker had stopped reading, so the image is forfeited rather
        # than indexed. Any non-zero value means the reclaim window is firing
        # on live transfers and is set too low.
        self.stores_untrusted = 0
        # Off for indexes whose connector carries no touches (the vLLM plugin).
        self.refresh_hits = verified_for_s is not None
        self.verified_for_s = verified_for_s or 0.0
        # Read once: `hold_admission` runs on the admission path. Not read
        # without the refresh, which never holds.
        self.defer_s = envs.OFFLOAD_LOOKUP_DEFER_S if self.refresh_hits else 0.0
        self._touch_wanted: set[int] = set()
        # hash -> monotonic of the last touch sent / the last evidence the
        # image was resident.
        self._touch_sent_at: dict[int, float] = {}
        self._verified_at: dict[int, float] = {}
        # hash -> monotonic of the first held admission; `defer_s` runs from
        # here, so re-sent touches cannot extend a hold.
        self._hold_started_at: dict[int, float] = {}
        # Holds that ran out; admitted unheld until evidence arrives.
        self._hold_expired: set[int] = set()
        self.touches_sent = 0
        self.touch_misses = 0
        self.loads_deferred_for_verify = 0
        self.verify_holds_expired = 0
        # A tier's own retention policy, told of landed loads, landed stores,
        # HBM restores, released requests and forgotten hashes (`load_landed`,
        # `stored`, `restored`, `released`, `forgotten`), and asked for its
        # counters (`stats`); None for a tier without one.
        self.retention = None

    # ------------------------------- stores -------------------------------- #
    def note_stored(self, h: int, *, found: bool = False) -> None:
        """A store landed in LMCache and the hash is now worth voting for.

        Called from the report the worker sends back, never at submission: a
        hash advertised before its bytes exist parks the next request over that
        prefix against a `get` that must miss. ``found``: the image was found
        by a lookup, not stored by this engine; it is indexed the same way but
        is no store event for the tier's retention policy.
        """
        h = int(h)
        self.hashes.add(h)
        # A fresh image of a demoted hash is warm again: drop a demote not yet
        # sent, or rewarm the codec if it was.
        self._undemote(h)
        # ...and one the index trimmed after demoting it still has its demote
        # queued: a fresh image must not be sent to the codec's evict end.
        self._demote_wanted.pop(h, None)
        # Reinsert at the young end whether or not it was already present, so a
        # re-stored prefix is treated as freshly used, then trim the cold end.
        self._hash_lru.pop(h, None)
        self._hash_lru[h] = None
        self._mark_verified(h)
        if self.retention is not None and not found:
            self.retention.stored(self, h)
        while len(self._hash_lru) > self._hash_cap:
            old, _ = self._hash_lru.popitem(last=False)
            self.hashes.discard(old)
            self._parent.pop(old, None)
            self._drop_touch_state(old)
            self.hashes_evicted += 1

    def forget(self, h: int) -> None:
        """Drop a hash whose load failed, so the next request does not retry."""
        self.hashes.discard(h)
        self._hash_lru.pop(h, None)
        self._parent.pop(h, None)
        self._drop_touch_state(h)
        if self.retention is not None:
            self.retention.forgotten(h)

    def note_parent(self, h: int, parent: int) -> None:
        """`h` is being stored by a request that resumed from `parent`."""
        self._parent[int(h)] = int(parent)
        if len(self._parent) > 2 * self._hash_cap + 1024:
            # Stores that never landed; drop what is no longer indexed.
            for k in [k for k in self._parent if k not in self.hashes]:
                del self._parent[k]

    def parent_of(self, h: int) -> int:
        """The image `h`'s storing request resumed from, or -1."""
        return self._parent.get(int(h), -1)

    def _count_use(self, h: int) -> None:
        h = int(h)
        self._uses[h] = self._uses.pop(h, 0) + 1
        while len(self._uses) > _USES_CAP:
            self._uses.popitem(last=False)

    def is_shared(self, h: int) -> bool:
        """Whether more than one request resumed from `h` (HBM or tier)."""
        return self._uses.get(int(h), 0) > 1

    def is_loading(self, h: int) -> bool:
        """Whether a tier load of `h` is offered and not yet settled."""
        return int(h) in self.pending_loads.values()

    def demote(self, h: int) -> bool:
        """A newer image of the same session landed: make `h` the first this
        index trims, and queue the same demote for the worker codec
        (`publish_reorders`). Not forgotten -- it is still loadable until it
        is evicted. Refused while `h` is shared or a load of it is pending.

        Decided here, not on the worker: only this index sees HBM restores
        and offered loads, so the codec moves nothing the index would keep."""
        h = int(h)
        if (
            not self.retires_superseded
            or h in self._demoted  # already demoted: once, until used again
            or h not in self._hash_lru
            or self.is_shared(h)
            or self.is_loading(h)
        ):
            return False
        self._hash_lru.move_to_end(h, last=False)
        self._demoted.add(h)
        self._rewarm_wanted.discard(h)
        self._demote_wanted[h] = None
        self.superseded_demoted += 1
        return True

    def queue_retirement(self, h: int) -> bool:
        """Queue `h` to be retired by a later landing store (`next_retirement`).
        Only on a tier that retires images, and never a shared image or one
        already queued."""
        h = int(h)
        if (
            not self.retires_superseded
            or h in self._retire_queue
            or h not in self.hashes
            or self.is_shared(h)
        ):
            return False
        self._retire_queue[h] = None
        if len(self._retire_queue) > _RETIRE_QUEUE_CAP:
            self._retire_queue.popitem(last=False)
        self.path_cap_queued += 1
        return True

    def next_retirement(self, op) -> int:
        """The oldest queued image still worth retiring, for the state store
        `op` to retire when it lands (`take_retirement`), or -1. Shared,
        loading and no longer indexed images, and `op`'s own, are dropped from
        the queue."""
        storing = int(op.prefix_hash)
        while self._retire_queue and self.retires_superseded:
            h, _ = self._retire_queue.popitem(last=False)
            if (
                h != storing
                and h in self.hashes
                and not self.is_shared(h)
                and not self.is_loading(h)
            ):
                self._retiring[(storing, int(op.generation))] = h
                if len(self._retiring) > _RETIRE_QUEUE_CAP:
                    self._retiring.popitem(last=False)
                return h
        return -1

    def take_retirement(self, op) -> int:
        """The image `next_retirement` gave the state store `op`, or -1.
        Forgotten either way: `op` has reported."""
        if not self._retiring:
            return -1
        return self._retiring.pop((int(op.prefix_hash), int(op.generation)), -1)

    def _undemote(self, h: int) -> None:
        """A request resumes from, or loads, an image this index demoted: back
        to the warm end here, and in the codec once the demote has gone out
        (a demote not yet sent is just dropped)."""
        if h not in self._demoted:
            return
        self._demoted.discard(h)
        if h in self._demote_wanted:
            del self._demote_wanted[h]
        else:
            self._rewarm_wanted.add(h)
        if h in self._hash_lru:
            self._hash_lru.move_to_end(h)

    def publish_reorders(self, connector) -> None:
        """Hand this pass's supersede demotes and rewarms to `connector`, for
        the workers to apply before this step's loads and stores. Never
        throttled: a dropped rewarm leaves an image in use at the evict end. A
        connector that will not carry them turns the retirement off."""
        if not (self._demote_wanted or self._rewarm_wanted):
            return
        demotes = list(self._demote_wanted)
        rewarms = list(self._rewarm_wanted)
        self._demote_wanted.clear()
        self._rewarm_wanted.clear()
        enqueue = getattr(connector, "enqueue_state_reorders", None)
        if enqueue is not None and enqueue(demotes, rewarms):
            self.superseded_rewarmed += len(rewarms)
            return
        logger.warning(
            "state offload: %s does not carry state demotes; superseded CPU "
            "state images are no longer retired early.",
            type(connector).__name__,
        )
        self.retires_superseded = False
        for h in self._demoted:
            if h in self._hash_lru:
                self._hash_lru.move_to_end(h)
        self._demoted.clear()

    def _drop_touch_state(self, h: int) -> None:
        self._demoted.discard(h)
        self._rewarm_wanted.discard(h)
        self._touch_wanted.discard(h)
        self._touch_sent_at.pop(h, None)
        self._verified_at.pop(h, None)
        self._end_hold(h)

    def _mark_verified(self, h: int) -> None:
        if self.refresh_hits:
            self._verified_at[h] = monotonic()
        self._end_hold(h)

    def _end_hold(self, h: int) -> None:
        self._hold_started_at.pop(h, None)
        self._hold_expired.discard(h)

    def could_serve(self, h: int) -> bool:
        """Whether a load for `h` could be offered at all: this tier can load
        AND believes it holds `h`.

        The membership+capability half of `request_load`'s guard (minus its
        per-request in-flight check), factored out so the admission-path voters
        -- `PageUnitCheckpointCoordinator._reachable` and
        `BlockManager._tier_can_serve` -- test exactly what `request_load` will
        accept and cannot drift from it. Mirroring only `h in hashes` there,
        without `can_load`, made a `kv_producer` (can_load=False, but `hashes`
        populated from its own stores) vote a tier hit it would then refuse: the
        right-to-left resumable scan stopped at the tier rung, skipped a
        still-resident HBM rung, and `request_load` returned False -- the
        boundary disowned and the HBM checkpoint forfeited to a full recompute.
        """
        return self.can_load and h in self.hashes

    # ------------------------------- touches ------------------------------- #
    def want_touch(self, h: int) -> None:
        """The resumable scan counted `h` as a hit; under `refresh_hits`, queue
        it for `take_touches`."""
        if self.refresh_hits and h in self.hashes:
            self._touch_wanted.add(h)

    def take_touches(self) -> list[int]:
        """Hashes to touch this step, drained; one touched within
        `_TIER_TOUCH_INTERVAL_S` is skipped (a waiting request votes every pass).
        """
        if not self._touch_wanted:
            return []
        now = monotonic()
        out = []
        for h in self._touch_wanted:
            if now - self._touch_sent_at.get(h, -inf) < _TIER_TOUCH_INTERVAL_S:
                continue
            self._touch_sent_at[h] = now
            out.append(h)
        self._touch_wanted.clear()
        self.touches_sent += len(out)
        return out

    def apply_touch_verdict(self, h: int, resident: bool) -> None:
        """A touch came back; gone drops `h` before a request parks on it."""
        if h not in self.hashes:
            return
        if not resident:
            # Stale: `h` was stored (again) after this touch looked.
            if self._verified_at.get(h, -inf) > self._touch_sent_at.get(h, -inf):
                return
            self.touch_misses += 1
            self.forget(h)
            return
        self._mark_verified(h)
        # The touch made it LMCache's youngest image; keep the cap's order.
        self._hash_lru.move_to_end(h)

    def publish_touches(self, connector) -> None:
        """Hand this pass's touches to `connector`. One that will not carry
        them turns the refresh off for good, so no admission waits out
        `defer_s` for a verdict that never comes."""
        if not self.refresh_hits:
            return
        hashes = self.take_touches()
        if not hashes:
            return
        enqueue = getattr(connector, "enqueue_state_touches", None)
        if enqueue is not None and enqueue(hashes):
            return
        logger.warning(
            "state offload: %s does not carry state touches; state images "
            "will not be refreshed in LMCache's LRU, and an image LMCache "
            "evicts is only noticed when a load misses.",
            type(connector).__name__,
        )
        self.refresh_hits = False

    def collect_touch_verdicts(self, connector) -> None:
        """Apply the verdicts `connector` reached TP quorum on."""
        take = getattr(connector, "take_state_touch_verdicts", None)
        if take is None:
            return
        for h, resident in take().items():
            self.apply_touch_verdict(h, resident)

    def hold_admission(self, h: int) -> bool:
        """Whether an admission restoring its state from `h` (-1: nothing
        outside HBM) waits a pass for its touch verdict: `h` not confirmed
        within `verified_for_s`. If the verdict is gone, `h` has left the index
        and the retry plans a lower boundary instead of parking on a miss.
        At most `defer_s` from the first hold.
        """
        defer_s = self.defer_s
        # `could_serve`: a store-only role indexes stores it never loads.
        if not self.refresh_hits or defer_s <= 0 or not self.could_serve(h):
            return False
        now = monotonic()
        verified = self._verified_at.get(h)
        if verified is not None and now - verified <= self.verified_for_s:
            return False
        if h in self._hold_expired:
            return False
        started = self._hold_started_at.setdefault(h, now)
        if now - started > defer_s:
            self._hold_expired.add(h)
            self.verify_holds_expired += 1
            if self.verify_holds_expired == 1:
                logger.warning(
                    "state offload: no touch verdict for a CPU state image "
                    "within OFFLOAD_LOOKUP_DEFER_S=%.1fs; admitting without it. "
                    "Touch verdicts are lost or late, e.g. a stalled step "
                    "(counted as state_offload_verify_holds_expired).",
                    defer_s,
                )
            return False
        # Ask for a touch; `take_touches` throttles the resend.
        self._touch_wanted.add(h)
        self.loads_deferred_for_verify += 1
        return True

    # -------------------------------- loads -------------------------------- #
    def request_load(self, req_id, h: int) -> bool:
        """Offer to fetch `h` back for `req_id`. False if this tier cannot.

        The guard between believing and delivering: a load is resolved only by
        a worker report, so offering one for a hash never stored would park the
        request against bytes no `get` can produce.
        """
        if not self.could_serve(h):
            # A store-only role (can_load False) or a hash never stored. Voting
            # for either parks the request against a report that never comes;
            # refuse so the boundary is disowned and recomputed.
            return False
        if req_id in self.pending_loads:
            # One request, one outstanding load: reports are keyed by request
            # id, so the first completion would unpark while the second is
            # still writing. No in-tree path reaches this today, and the
            # refusal costs only a disown.
            logger.warning(
                "state offload: request %s already has a load in flight; "
                "refusing a second one and letting the boundary be disowned.",
                req_id,
            )
            return False
        self.pending_loads[req_id] = int(h)
        self.loads_attempted += 1
        # Its rewarm rides the same metadata as the load and is applied first,
        # so no store queued ahead of the load evicts it.
        self._undemote(int(h))
        return True

    def complete_load(self, req_id) -> None:
        """The bytes landed in the request's slot.

        The hash stays indexed: a load reads LMCache, it does not consume it,
        and the next request over the same prefix must still find it.
        """
        h = self.pending_loads.pop(req_id, None)
        if h is not None:
            if self.retention is not None:
                self.retention.load_landed(self, req_id, h)
            self.loads_completed += 1
            self._count_use(h)
            # The codec's `get` made this image its youngest; keep the same
            # order so the cap trims what the codec will trim.
            if h in self._hash_lru:
                self._hash_lru.move_to_end(h)
                self._mark_verified(h)

    def fail_load(self, req_id) -> None:
        """No bytes came back. Retract the claim as well as counting it.

        A miss is the only evidence that LMCache's LRU dropped what this index
        advertises, so it has to be what un-advertises it. Leaving the hash makes
        every later request over that prefix park, miss and recompute.
        """
        h = self.pending_loads.pop(req_id, None)
        if h is None:
            return
        self.loads_failed += 1
        self.forget(h)

    def abandon_load(self, req_id) -> None:
        """The request went away before its bytes did. Neither outcome.

        Not `fail_load`: an abort says nothing about the bytes, and forgetting
        a loadable hash sends the next request back to a full recompute.
        """
        self.pending_loads.pop(req_id, None)

    # ------------------------------ retention ------------------------------ #
    def on_restore(self, h: int) -> None:
        """A request resumed from HBM image `h`. Passed on to the tier's
        retention policy, if it has one."""
        self._count_use(h)
        # Its prefix is in use again: its CPU image is no longer retired.
        self._undemote(int(h))
        if self.retention is not None:
            self.retention.restored(self, int(h))

    def on_release(self, req_id, resumed: int, stored, is_shared) -> None:
        """`req_id`'s blocks are released: `resumed` is the HBM image it
        resumed from (-1 for none), `stored` the images it left in HBM, and
        `is_shared(h)` whether HBM saw `h` restored by more than one request.
        Passed on to the tier's retention policy, if it has one."""
        if self.retention is not None:
            self.retention.released(self, req_id, resumed, stored, is_shared)

    def stats(self) -> dict[str, int]:
        """Counters for the periodic `state checkpoints:` line.

        Read the load counters together: `failed / attempted` is this index's
        false-positive rate, and `attempted - completed - failed` is what is in
        flight or was abandoned by an aborted request. Read the store counters
        the same way, and read `stores_completed` against `checkpoints_kept`:
        the gap is how much of what HBM keeps the CPU tier never received.
        """
        return {
            # Store leg. `attempted - completed - failed` is in flight;
            # `refused` is a wiring fault, not backpressure -- any non-zero
            # value means the connector never took the store at all.
            "stores_attempted": self.stores_attempted,
            "stores_completed": self.stores_completed,
            "stores_failed": self.stores_failed,
            "stores_refused": self.stores_refused,
            "stores_untrusted": self.stores_untrusted,
            # Load leg.
            "loads_attempted": self.loads_attempted,
            "loads_completed": self.loads_completed,
            "loads_failed": self.loads_failed,
            "indexed": len(self.hashes),
            # Hashes dropped at `_hash_cap`, which tracks the worker codec's
            # LRU state-entry bound (`OFFLOAD_STATE_CPU_SIZE`). Each one is an
            # image the CPU tier has most likely dropped too; a value climbing
            # far past `indexed` means the state budget is smaller than the
            # reusable working set.
            "hashes_evicted": self.hashes_evicted,
            # Images demoted because a newer image of the same session landed.
            "superseded_demoted": self.superseded_demoted,
            # Demoted images used again after the demote went out, whose
            # rewarm was handed to the workers.
            "superseded_rewarmed": self.superseded_rewarmed,
            # Per-path cap (`ATOM_STATE_CHECKPOINTS_PER_PATH`): images queued
            # past the cap, and those retired by a landing store.
            **(
                {
                    "path_cap_queued": self.path_cap_queued,
                    "path_cap_retired": self.path_cap_retired,
                }
                if self.path_cap_queued
                else {}
            ),
            # Hit refresh. `touch_misses`: images a touch found gone, which
            # left the index (one a load was already offered on also counts in
            # `loads_failed`). `loads_deferred_for_verify`: admission passes
            # held. `verify_holds_expired`: holds that got no verdict within
            # `defer_s`; non-zero means verdicts are lost or late (e.g. a
            # stalled step).
            "touches_sent": self.touches_sent,
            "touch_misses": self.touch_misses,
            "loads_deferred_for_verify": self.loads_deferred_for_verify,
            "verify_holds_expired": self.verify_holds_expired,
            # The tier's retention policy, if any (`retention.stats`).
            **(self.retention.stats() if self.retention is not None else {}),
        }


def tier_verified_for_s(pool_gib: float) -> float:
    """How long an image counts as resident after the last store, load or
    touch; either error costs a held pass or a missed load, not wrong output."""
    window = pool_gib * _TIER_VERIFIED_S_PER_GIB
    return min(max(window, _TIER_VERIFIED_MIN_S), _TIER_VERIFIED_MAX_S)


#: The offload layouts whose state each tier backend keeps (a worker half that
#: builds a `StateOffloadTier`): the one table the engine's capability and the
#: Store's connector classes read. `dense` has no per-request state and `hybrid`
#: (DSV4) keeps its own in the SLOT sidecar. `qwen` subclasses the K3 tier.
STATE_TIER_LAYOUTS = {
    "lmcache_offload": frozenset({"kimi_k3", "qwen"}),
    # `m3`'s state is a draft window kept as state (`spec_decode.draft_window`).
    "mooncake_store": frozenset({"kimi_k3", "m3"}),
}

#: The connector backends whose worker half can build a `StateOffloadTier`.
#: `multi` qualifies when it lists exactly one.
_STATE_TIER_BACKENDS = frozenset(STATE_TIER_LAYOUTS)
#: Of those, the ones whose tier joins a stage that holds no state (`NullStateCodec`).
_EMPTY_IMAGE_BACKENDS = frozenset({"mooncake_store"})


def tier_keeps_state(backend: str | None, layout: str, config) -> bool:
    """Whether `backend`'s state tier keeps `config`'s per-request state under
    `layout`: a listed layout, for a config that holds such state."""
    from atom.model_engine.per_request_state import holds_per_request_state

    return layout in STATE_TIER_LAYOUTS.get(backend, ()) and holds_per_request_state(
        config
    )


#: Of those, the layouts that keep the tier under PP. K3's and M3's draft
#: window PAGE checkpoints span the stages (`paged_checkpoints_span_pipeline`);
#: Qwen keeps fork checkpoints under PP, publishes no layout id, and its worker
#: turns the tier off.
_PP_STATE_TIER_LAYOUTS = frozenset({"kimi_k3", "m3"})


def state_tier_spans_pipeline(layout: str) -> bool:
    """Whether `layout` keeps its state tier under PP."""
    return layout in _PP_STATE_TIER_LAYOUTS


#: Roles from which the worker will save / load. Mirrors `_do_save` / `_do_load`
#: in `OffloadWorkerMixin`; the state legs ride those same halves.
_SAVE_ROLES = frozenset({"offload", "kv_both", "kv_producer"})
_LOAD_ROLES = frozenset({"offload", "kv_both", "kv_consumer"})


@dataclass(frozen=True)
class StateTierCapability:
    """What the worker half will actually do for the state tier.

    Derived from configuration, not from the connector's public name. The name
    only says which connector class is constructed; whether that class builds a
    `StateOffloadTier` depends on the layout it resolves, the pipeline depth
    for a layout whose checkpoints do not span stages, and the role it was
    given. The engine used to install a `StateOffloadIndex` for any
    `lmcache_offload`, so any `dense`/`hybrid` run got an index against a
    worker that would never build the tier. That mismatch is what left stores
    emitted with nowhere to go, and it is the common root of the tier-none
    fallback paths.

    `reason` is filled in whenever the tier is off, so the log names which check
    refused it rather than leaving the operator to guess.
    """

    can_store_state: bool
    can_load_state: bool
    reason: str = ""
    # A PP stage holding none of the state joins the tier at no bytes: the
    # Mooncake Store's no-op codec answers for it.
    keeps_empty_images: bool = False

    @property
    def hosts_state_tier(self) -> bool:
        """Whether to build the engine-side index at all.

        Either leg is enough to need one: a store-only role still has to hold
        pins and settle reports, and a load-only role still has to vote.
        """
        return self.can_store_state or self.can_load_state


def _offload_subconfig(cfg: dict) -> tuple[dict | None, str]:
    """The one offload sub-connector under `multi`, or a reason there is none.

    Exactly one, as asked: the tier's bytes ride a specific connector's worker
    half and its completions ride that connector's `get_finished`, so two
    providers would each hold half an answer and a request parked on the wrong
    one would never be reported.

    Two offload sub-connectors (e.g. `[lmcache_offload(dense),
    lmcache_offload(kimi_k3)]`) is refused *loudly* here -- and, for any two
    offload backends, by `_build_subconnectors` when the composite is built --
    rather than degraded to a no-tier fallback. A silent
    fallback disabled the state tier but left the KV load path live: dense won
    `get_num_new_matched_tokens` and queued its H2D, the tier never armed, and
    the prefill forward ran over the block table dense's worker was still
    writing -- torn KV, silent wrong output, and a `finished_loading` the
    scheduler never accounted (review round 5, finding 0). Making it a startup
    `ValueError` keeps that half-configured composite unreachable and names the
    cause where the operator can act on it. A composite with *no* offload sub is
    still a soft no-tier (`None`), the legal `[producer]`-only shape.
    """
    subs = [s for s in (cfg.get("connectors") or ()) if isinstance(s, dict)]
    offload = [s for s in subs if s.get("kv_connector") in _STATE_TIER_BACKENDS]
    if not offload:
        return None, "multi lists no offload connector"
    if len(offload) > 1:
        raise ValueError(
            f"kv_transfer_config: `multi` lists {len(offload)} offload "
            "connectors, but the state tier's bytes and completions ride one "
            "connector's worker half -- two would each hold half an answer and "
            "a request parked on the wrong one would never be reported. Use at "
            "most one offload sub-connector."
        )
    return offload[0], ""


class _SubConnectorView:
    """`config` with one `multi` sub-connector's transfer config in front.

    Attribute lookups fall through to the real config, so the model fields the
    layout selector reads are unchanged; only `kv_transfer_config` is replaced.
    """

    def __init__(self, config, sub: dict) -> None:
        self._config = config
        self.kv_transfer_config = sub

    def __getattr__(self, name):
        # __getattr__ only fires for names normal lookup misses, so if `_config`
        # itself is unbound -- a pickle/deepcopy probe, or a raise between
        # `__new__` and the assignment in `__init__` -- reading `self._config`
        # here re-enters __getattr__ for "_config" and recurses to
        # RecursionError. This view is built at `BlockManager.__init__`, so that
        # blast radius is engine startup. Fail as an ordinary missing attribute.
        if name == "_config":
            raise AttributeError(name)
        return getattr(self._config, name)


def state_tier_capability(config) -> StateTierCapability:
    """What the worker will do for the state tier, decided from config alone.

    A capability descriptor rather than a name check, because the two are not
    the same question and the worker refuses on conditions the name cannot see
    (no transfer config, a `multi` composite with no offload sub, an unknown
    explicit override, a layout that offloads no state, `pp_size > 1` for a
    layout not in `_PP_STATE_TIER_LAYOUTS`, or a `kv_role` that neither saves
    nor loads). Config alone because this runs in the engine process at
    `BlockManager.__init__`, before any worker connector exists -- so it must
    agree with the worker by construction, which is why the layout comes from
    the same `select_offload_layout` the worker uses and the roles from the
    same sets `OffloadWorkerMixin` reads.

    A false negative (tier off) is much cheaper than a false positive: off
    costs reuse, on-against-a-worker-that-refuses parks requests against loads
    nobody can report.
    """
    from atom.kv_transfer.offload.config import select_offload_layout

    none = StateTierCapability(False, False, "")
    name, cfg, why = _offload_connector(config)
    if name is None:
        return replace(none, reason=why)
    if name not in _STATE_TIER_BACKENDS:
        return replace(none, reason=f"connector {name!r} hosts no state tier")

    # The layout selector reads `config.kv_transfer_config`, and under `multi`
    # the interesting one is the sub-connector's -- an `offload_layout`
    # override lives there, not on the composite. Model fields still come
    # from the real config.
    top = getattr(config, "kv_transfer_config", None)
    layout_config = config if cfg is top else _SubConnectorView(config, cfg)
    try:
        layout = select_offload_layout(layout_config)
    except ValueError as exc:  # an unknown explicit override
        return replace(none, reason=str(exc))
    if not tier_keeps_state(name, layout, config):
        return replace(none, reason=f"{name} keeps no {layout!r} state")
    pp_size = int(getattr(config, "pipeline_parallel_size", 1) or 1)
    if pp_size > 1 and not state_tier_spans_pipeline(layout):
        return replace(
            none,
            reason=f"layout {layout!r} keeps no state tier at "
            f"pipeline_parallel_size={pp_size}",
        )

    role = cfg.get("kv_role", "offload")
    can_store = role in _SAVE_ROLES
    can_load = role in _LOAD_ROLES
    if not (can_store or can_load):
        return replace(none, reason=f"kv_role {role!r} neither saves nor loads")
    return StateTierCapability(
        can_store, can_load, keeps_empty_images=name in _EMPTY_IMAGE_BACKENDS
    )


def state_tier_cpu_bytes() -> int:
    """CPU bytes the state tier may keep per worker (`OFFLOAD_STATE_CPU_SIZE`,
    GiB, default 32), carved from the paged-KV LMCache pool it shares.

    Under PP this is the stages' average, not each stage's cap: the stages pool
    it and every stage keeps the same number of images
    (`state_tier_cpu_entries`), so a stage holds that count times its own image.
    A stage whose image is larger than the average holds more than this, while
    `scale_cpu_size_for_pp` gives it a pool by layer count, so
    `LMCACHE_MAX_LOCAL_CPU_SIZE` has to fit the stage with the most state per
    layer (stage 0 of Kimi-K3 at PP8).
    """
    return int(float(os.environ.get("OFFLOAD_STATE_CPU_SIZE", "32")) * (1 << 30))


def _lmcache_engine_config(config):
    """The LMCache config this engine's offload connector builds; raises when
    LMCache or its config cannot be read."""
    from atom.kv_transfer.offload.config import build_lmcache_config

    # Under `multi` the lmcache.* keys (chunk_size, offload_layout) live on
    # the offload SUB-connector, not the composite: passing the composite read
    # a zero chunk grid. Unwrapped as `state_tier_capability` unwraps it.
    return build_lmcache_config(_offload_connector(config)[1])


def _offload_connector(config) -> tuple[str | None, dict, str]:
    """The state tier's connector name and transfer config, `multi` unwrapped;
    a None name comes with the reason there is none."""
    cfg = getattr(config, "kv_transfer_config", None) or {}
    if not isinstance(cfg, dict):
        return None, {}, "no kv_transfer_config"
    if cfg.get("kv_connector") == "multi":
        sub, why = _offload_subconfig(cfg)
        if sub is None:
            return None, {}, why
        cfg = sub
    return cfg.get("kv_connector", "moriio"), cfg, ""


def state_tier_cpu_entries(spec, config) -> int:
    """Checkpoint images each worker's state tier keeps.

    One reader for both halves: the worker's `StateByteCodec` evicts against
    it and the engine's `StateOffloadIndex` mirrors it.

    Under PP the stages' budgets are pooled and split by image bytes, as
    `scale_cpu_size_for_pp` splits the KV pool by layers, so every stage keeps
    the same count. Split evenly, a stage with a smaller image would keep
    images whose other parts the largest-image stage had already evicted, and
    a load needs every stage's part. The total across stages is unchanged.
    """
    if not spec.pipeline_op_bytes:
        return state_tier_cpu_bytes() // spec.image_bytes
    stages = int(getattr(config, "pipeline_parallel_size", 1) or 1)
    return state_tier_cpu_bytes() * stages // spec.pipeline_op_bytes


def state_tier_index_cap(spec, config) -> int | None:
    """The engine index's entry cap: the CPU tier's, or None for the Mooncake
    Store, which evicts on its own and whose touches report what is gone."""
    if spec is None or _offload_connector(config)[0] == "mooncake_store":
        return None
    return state_tier_cpu_entries(spec, config)


def state_tier_chunk_tokens(config) -> int:
    """The tier's chunk size in tokens for the joint KV leg (LMCache's, or
    the Mooncake Store's `mooncake_store.chunk_tokens`), or 0.

    Decided from config for the same reason `state_tier_capability` is: this
    runs in the engine process at `BlockManager.__init__`, and the scheduler
    holds whatever `get_kvconnector` returned -- a connector object without
    `chunk_size` would zero this and disable the joint KV load silently. The KV
    leg moves whole LMCache chunks, so a joint boundary has to be a multiple of
    this.

    Kept out of `state_tier_capability` on purpose: that check is pure and has a
    second caller (`hosts_state_tier`), and this reaches into LMCache -- an
    optional dependency whose absence must not warn on an engine that hosts no
    tier. Call this only when the capability says a tier is hosted; the WARNING
    below is then worth printing, because a missing chunk size really does
    disable the joint KV load.
    """
    try:
        name, cfg, _ = _offload_connector(config)
        if name == "mooncake_store":
            from atom.kv_transfer.offload.mooncake_store.config import (
                store_chunk_tokens,
            )

            return store_chunk_tokens(cfg)
        return int(_lmcache_engine_config(config).chunk_size)
    except Exception:
        # Blind on purpose: this runs at model load, the import reaches a
        # third-party package that may be absent entirely, and the only
        # consequence of not knowing the chunk size is that the joint KV load
        # stays off. Refusing to start would be worse.
        logger.warning(
            "state offload: could not read the LMCache chunk size; the joint "
            "KV load needs it and stays off",
            exc_info=True,
        )
        return 0


def state_tier_verified_for_s(config) -> float:
    """`tier_verified_for_s` for one worker's LMCache CPU pool, the floor
    when it cannot be read or the tier is a Mooncake Store. Like
    `state_tier_chunk_tokens`, call it only when a tier is hosted."""
    if _offload_connector(config)[0] == "mooncake_store":
        # The Store evicts on its own clock; a touch's read lease lasts 10 s.
        return _TIER_VERIFIED_MIN_S
    try:
        pool_gib = float(_lmcache_engine_config(config).max_local_cpu_size)
    except Exception:  # noqa: BLE001 - `state_tier_chunk_tokens` logged why
        logger.warning(
            "state offload: LMCache's CPU pool size is unknown; a confirmed "
            "state image is trusted for %.0f s",
            _TIER_VERIFIED_MIN_S,
        )
        pool_gib = 0.0
    return tier_verified_for_s(pool_gib)
