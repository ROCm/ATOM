# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which superseded objects of the Mooncake Store tiers the engine retires: the
state images of `state_tier` and the SWA tails of `muse_swa` share one
retention policy, keyed by an int hash or a digest bytes."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, MutableMapping
from dataclasses import dataclass
from itertools import count
from math import inf

from atom.kv_transfer.disaggregation.types import StateTouchId
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.utils import envs

logger = logging.getLogger("atom")

# Requests, successors, retired objects and in-flight removals remembered at once.
RETENTION_CAP = 1 << 14
# Seconds from a retired object's retirement to its removal. The Store refuses
# to remove a key under a read lease, and one may be on the object: the
# releasing request's own if it ran under 10 s, or the next turn's, whose lookup
# asked for it too before its load of the newer one retired it. The margin
# covers a lookup, touch or load that was already on its way.
_REMOVE_DELAY_S = store_client.READ_LEASE_S + 1.0


def store_drop_superseded_enabled(config, *, label: str) -> bool:
    """Whether ``ATOM_STORE_STATE_DROP_SUPERSEDED`` applies to this engine: off
    unless the switch is set, and off with one warning when more than one DP
    rank shares the Store namespace without session affinity. The decision is
    cached on `config`, so the state tier and the SWA tails decide once."""
    decision = getattr(config, "_store_drop_superseded", None)
    if decision is not None:
        return decision
    enabled = bool(envs.ATOM_STORE_STATE_DROP_SUPERSEDED)
    if enabled:
        dp_size = int(config.parallel_config.data_parallel_size)
        if dp_size > 1 and not envs.ATOM_DP_SESSION_AFFINITY:
            # Every DP rank reads and writes the same keys, and the policy sees
            # only this engine's resumes: an object another rank resumes from
            # would not count as shared. Session affinity leaves that to the
            # objects conversations share, and to conversations without a
            # session id.
            logger.warning(
                "%s: ATOM_STORE_STATE_DROP_SUPERSEDED is off: %d DP ranks share "
                "the Store namespace, and the policy counts only this engine's "
                "resumes; ATOM_DP_SESSION_AFFINITY=1 turns it on",
                label,
                dp_size,
            )
            enabled = False
    try:
        config._store_drop_superseded = enabled
    except (AttributeError, TypeError):
        pass
    return enabled


@dataclass(frozen=True)
class StateProbeId(StateTouchId):
    """One question whether an image is in the Store. It goes to the workers and
    comes back as a touch does, but they ask it without a read lease."""

    asked_at: float


class SupersededImages:
    """``ATOM_STORE_STATE_DROP_SUPERSEDED``: the Store tiers' retention policy on
    the engine's `StateOffloadIndex` (`StateOffloadIndex.retention`) and on
    `muse_swa`'s tail index.

    A request that resumed from object H (an HBM checkpoint, a Store load that
    landed for it, or a Store tail hit) and stored a newer object makes H
    superseded: the next turn of its conversation resumes from one of those,
    and H only holds Store capacity the KV chunks could use. H is retired --
    dropped from the index, kept out of discovery, and removed (non-force) by
    every holder `_REMOVE_DELAY_S` later, or at once under the grace window --
    once the Store is known to have a successor: its store or a load of it
    landed, or every worker found it when asked, within the index's verified
    window. A prompt-end image lands before its request decodes, often longer
    ago than that, so the release asks for it (`take_probes`), and H goes when
    the answers are in. An unanswered question says nothing: H waits for the
    next evidence, and with a successor found gone it stays. Until then H is
    the fallback, so a resume normally has one of the two. Not always: the
    Store may evict the successor between that evidence and the next turn,
    which only a later miss of it shows.

    The question grants no read lease. Mooncake evicts the oldest lease first, so
    an image leased at every release would move behind the KV chunks of other
    conversations, and the Store would evict those chunks in its place.

    An object more than one request resumed from -- HBM restores (`restored`)
    and Store loads (`load_landed`) counted together, as they happen -- is a
    shared prefix and stays; that is checked again when a deferred retirement
    comes due. An object stored again is live again: its unsent removal and any
    pending retirement of it are dropped.

    With `grace_seconds` > 0 a superseded object is queued for grace that long
    instead of being retired at once; a touch (`load_started`, `stored`,
    `restored`, `resumed`) cancels its grace and keeps it shared. With
    `defer_loads` (the SWA tails), a retirement that comes due while a load of
    the object is in flight is deferred until that load ends; in-flight loads
    are read from `inflight_loads` (the tail scheduler's own load map) and
    bounded to `RETENTION_CAP`.
    """

    def __init__(
        self,
        *,
        grace_seconds: float = 0.0,
        clock: Callable[[], float] | None = None,
        defer_loads: bool = False,
        inflight_loads: MutableMapping | None = None,
    ) -> None:
        self._grace_seconds = max(0.0, float(grace_seconds))
        self._clock = clock
        self._defer_loads = bool(defer_loads)
        # In-flight loads: request token -> object key. The SWA scheduler hands
        # over its own map (`_swa_load_digest`), so both read one map.
        self._loading = OrderedDict() if inflight_loads is None else inflight_loads
        self._resumed_from: OrderedDict = OrderedDict()
        # image -> requests that resumed from it (HBM restores + Store loads).
        self._uses: OrderedDict = OrderedDict()
        # superseded image -> (successors any of which retires it, is_shared)
        self._waiting: OrderedDict = OrderedDict()
        self._by_successor: dict = {}
        # superseded object -> (deadline monotonic, is_shared) awaiting grace expiry
        self._grace: OrderedDict = OrderedDict()
        # tail objects whose retirement waits for an in-flight load: key -> is_shared
        self._deferred: OrderedDict = OrderedDict()
        # Store residency evidence of this policy's own: landed stores and loads,
        # and questions every worker answered with the image present.
        self._fresh: OrderedDict = OrderedDict()
        # Images to ask the Store for with the next metadata; an idle engine does
        # not step for them alone.
        self._probes: OrderedDict = OrderedDict()
        self._generation = count()
        self.retired: OrderedDict = OrderedDict()
        # retired object -> `self._now()` its removal is due, soonest first
        self._pending: OrderedDict = OrderedDict()
        self.images_retired = 0
        self.images_grace_queued = 0
        self.images_grace_cancelled = 0
        self.successors_gone = 0
        self.probes_unanswered = 0

    # -- index events ------------------------------------------------------
    def load_landed(self, index, req_id, h) -> None:
        self._resumed_from[req_id] = h
        # A load that settles after its request was released is never taken.
        while len(self._resumed_from) > RETENTION_CAP:
            self._resumed_from.popitem(last=False)
        self._count_use(h)
        self._resident(index, h)

    def load_started(self, index, h, token=None) -> None:
        """A load of `h` started: cancel its grace and, with `defer_loads`,
        remember the in-flight load under `token` (the request's id)."""
        self._cancel_grace(h)
        if not self._defer_loads:
            return
        token = h if token is None else token
        self._loading[token] = h
        if isinstance(self._loading, OrderedDict):
            self._loading.move_to_end(token)
        while len(self._loading) > RETENTION_CAP:
            self._loading.pop(next(iter(self._loading)))
        self._deferred.pop(h, None)

    def load_done(self, index, h, token=None) -> None:
        """An in-flight load of `h` ended: retire `h` if its grace or deferral
        is over, it is still in `index`, nobody shares it and no other load of
        it is still in flight."""
        token = h if token is None else token
        if self._loading.get(token) == h:
            self._loading.pop(token, None)
        if h in self._deferred:
            check = self._deferred.pop(h)
            if (
                h in index.hashes
                and not self._loading_for(h)
                and not self._shared(h, check)
            ):
                self._retire(index, h)

    def restored(self, index, h) -> None:
        self._count_use(h)

    def resumed(self, index, h, *, counted: bool = True) -> None:
        """A request resumed from `h`: cancel its grace and, when this request
        has not counted `h` yet, count the resume."""
        if counted:
            self._count_use(h)
        else:
            self._cancel_grace(h)

    def stored(self, index, key) -> None:
        # Stored again: live, whatever was planned for it.
        self._cancel_grace(key)
        self.retired.pop(key, None)
        self._pending.pop(key, None)
        self._deferred.pop(key, None)
        self._drop_waiting(key)
        self._resident(index, key)

    def released(self, index, req_id, resumed, stored, is_shared, prompt_chain) -> None:
        loaded = self._resumed_from.pop(req_id, -1)
        if resumed == -1:
            resumed = loaded
        left = {h for h in stored if h != resumed}
        if resumed == -1 or not left or self._shared(resumed, is_shared):
            return
        # Prompt images only, shallowest first: a decode boundary's prefix holds
        # sampled tokens, which the next turn need not repeat.
        newer = [h for h in prompt_chain() if h in left]
        if not newer:
            return
        if any(self._is_fresh(index, h) for h in newer):
            self._schedule_retire(index, resumed, is_shared)
            return
        successors = self._waiting.pop(resumed, (set(), None))[0].union(newer)
        self._waiting[resumed] = (successors, is_shared)
        for h in newer:
            self._by_successor.setdefault(h, set()).add(resumed)
        while len(self._waiting) > RETENTION_CAP:
            self._drop_waiting(next(iter(self._waiting)))
        # Ask the Store for the deepest that landed: the next turn resumes from it.
        landed = next((h for h in reversed(newer) if h in index.hashes), None)
        if landed is not None:
            self._probes[landed] = None

    def stats(self) -> dict[str, int]:
        """Counters for the periodic `state checkpoints:` line.
        `successors_gone`: successors a question found gone, which then left the
        index; `probes_unanswered`: questions that no worker found gone and not
        every worker answered."""
        out = {
            "images_retired": self.images_retired,
            "successors_gone": self.successors_gone,
            "probes_unanswered": self.probes_unanswered,
        }
        if (
            self._grace_seconds > 0.0
            or self.images_grace_queued
            or self.images_grace_cancelled
        ):
            out["images_grace_queued"] = self.images_grace_queued
            out["images_grace_cancelled"] = self.images_grace_cancelled
        return out

    def forgotten(self, h) -> None:
        # Out of the index: earlier residency evidence no longer holds, and a
        # later discovery (`note_stored(found=True)`) does not restore it.
        self._fresh.pop(h, None)
        self._grace.pop(h, None)

    def _now(self) -> float:
        return time.monotonic() if self._clock is None else self._clock()

    def drain_due(self, index, now=None) -> int:
        """Retire grace-period entries whose deadline has passed."""
        if not self._grace:
            return 0
        now = self._now() if now is None else now
        retired = 0
        while self._grace:
            key, (deadline, is_shared) = next(iter(self._grace.items()))
            if deadline > now:
                break
            self._grace.popitem(last=False)
            if key not in index.hashes or self._shared(key, is_shared):
                continue
            if self._defer_loads and self._loading_for(key):
                self._defer(key, is_shared)
            else:
                self._retire(index, key)
                retired += 1
        return retired

    # -- questions ---------------------------------------------------------
    def take_probes(self) -> list[StateProbeId]:
        """What to ask the Store with this step, each handed over once."""
        if not self._probes:
            return []
        now = self._now()
        probes = [StateProbeId(h, next(self._generation), now) for h in self._probes]
        self._probes.clear()
        return probes

    def apply_probe_verdict(
        self, index, probe: StateProbeId, resident: bool | None
    ) -> None:
        """A question came back: every worker found the image (`resident`), one
        did not, or not every worker answered (None), which says nothing. A gone
        image leaves the index, unless it was stored or loaded after the question
        went out."""
        h = probe.prefix_hash
        if resident is None:
            self.probes_unanswered += 1
        elif resident:
            self._resident(index, h)
        elif h in index.hashes and self._fresh.get(h, -inf) <= probe.asked_at:
            self.successors_gone += 1
            index.forget(h)

    def superseded(self, index, old, new, shared_check=None) -> None:
        """Indexed object `new` supersedes `old`: schedule it for grace or
        retirement."""
        if old == new or old not in index.hashes:
            return
        check = None if shared_check is None else lambda _key, fn=shared_check: fn()
        if self._shared(old, check):
            return
        self._schedule_retire(index, old, check)

    # -- removals ----------------------------------------------------------
    def store_enqueued(self, hashes: Iterable[int]) -> None:
        """Stores of `hashes` go to the workers: a removal held for one of them
        must not run after its put."""
        for h in hashes:
            self._pending.pop(h, None)

    def has_removes(self) -> bool:
        """Whether a removal is due. One that is not does not count: the idle
        loop polls while this is true."""
        return bool(self._pending) and (
            next(iter(self._pending.values())) <= self._now()
        )

    def take_removes(self):
        """The removals that are due, each handed over once."""
        removes = []
        while self.has_removes():
            removes.append(self._pending.popitem(last=False)[0])
        return removes

    # -- internals ---------------------------------------------------------
    def _count_use(self, key) -> None:
        self._cancel_grace(key)
        self._uses[key] = self._uses.pop(key, 0) + 1
        while len(self._uses) > RETENTION_CAP:
            self._uses.popitem(last=False)

    def _shared(self, key, is_shared) -> bool:
        """More than one request resumed from `key`: the HBM restores and
        Store loads this policy counted, or HBM's own record while it holds
        the image. `is_shared` is `None` or takes the key."""
        return self._uses.get(key, 0) > 1 or bool(
            is_shared is not None and is_shared(key)
        )

    def _loading_for(self, key) -> bool:
        return any(loaded == key for loaded in self._loading.values())

    def _defer(self, key, is_shared) -> None:
        self._deferred[key] = is_shared
        self._deferred.move_to_end(key)
        while len(self._deferred) > RETENTION_CAP:
            self._deferred.popitem(last=False)

    def _is_fresh(self, index, h: int) -> bool:
        # Still indexed too: a failed load, or a touch or question that found it
        # gone since the evidence, has taken it out, and it is no fallback then.
        at = self._fresh.get(h)
        window = index.verified_for_s
        return (
            at is not None
            and window > 0
            and self._now() - at <= window
            and h in index.hashes
        )

    def _resident(self, index, h: int) -> None:
        if h not in index.hashes:
            # A failed load (or a touch or question that found it gone) dropped h
            # meanwhile: as at release (`_is_fresh`), an unindexed image is no
            # fallback.
            return
        self._fresh[h] = self._now()
        self._fresh.move_to_end(h)
        while len(self._fresh) > RETENTION_CAP:
            self._fresh.popitem(last=False)
        for old in list(self._by_successor.get(h, ())):
            entry = self._waiting.get(old)
            if entry is not None and not self._shared(old, entry[1]):
                self._schedule_retire(index, old, entry[1])
            else:
                self._drop_waiting(old)

    def _cancel_grace(self, h) -> bool:
        if self._grace.pop(h, None) is None:
            return False
        self.images_grace_cancelled += 1
        # Touched while waiting to retire: shared, so it stays when due.
        self._uses[h] = max(2, self._uses.pop(h, 0))
        while len(self._uses) > RETENTION_CAP:
            self._uses.popitem(last=False)
        return True

    def _schedule_retire(self, index, key, is_shared) -> None:
        self._drop_waiting(key)
        if self._grace_seconds > 0.0:
            if key not in self._grace:
                self._grace[key] = (self._now() + self._grace_seconds, is_shared)
                self.images_grace_queued += 1
                while len(self._grace) > RETENTION_CAP:
                    self._grace.popitem(last=False)
            return
        if self._defer_loads and self._loading_for(key):
            self._defer(key, is_shared)
            return
        self._retire(index, key)

    def _drop_waiting(self, old) -> None:
        entry = self._waiting.pop(old, None)
        if entry is None:
            return
        for h in entry[0]:
            olds = self._by_successor.get(h)
            if olds is not None:
                olds.discard(old)
                if not olds:
                    del self._by_successor[h]

    def _retire(self, index, key) -> None:
        self._drop_waiting(key)
        # Images waiting on key keep waiting: key leaves the index here, so a
        # load of it that lands later is no evidence (`_resident`); only key
        # stored again -- live again -- retires them.
        index.forget(key)
        self._deferred.pop(key, None)
        self.retired[key] = None
        self.retired.move_to_end(key)
        delay = 0.0 if self._grace_seconds >= _REMOVE_DELAY_S else _REMOVE_DELAY_S
        self._pending[key] = self._now() + delay
        self._pending.move_to_end(key)
        while len(self.retired) > RETENTION_CAP:
            # A lookup may find it again from here on: it is not removed either.
            self._pending.pop(self.retired.popitem(last=False)[0], None)
        self.images_retired += 1
