# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Offload load wait: tier-load completions seen before `schedule()`.

Without it a waiting request with a tier hit parks inside `schedule()`, its
load leaves with that step's batch and lands within milliseconds, but the
engine reads worker completions only through the query answered after a
forward: the request prefills one or two forwards later.

`OffloadLoadWait` is the engine step hook (`EngineCore.step_hooks`) that fixes
this; nothing of it lives on the engine or the scheduler. Before each
`schedule()` it

1. runs that tick's early tier load ahead of `schedule()` (`prestart_tier_loads`,
   which `schedule()` then skips: `EarlyLoadState.take_tick_pass`) and ships
   the loads it started at once;
2. when a load ended since the last answer -- a worker rang the KV progress
   doorbell (`progress_doorbell`), which sets the engine's KV progress event --
   fetches one completion answer requested after that ring, so a landed load
   is admitted by this `schedule()` (`ATOM_OFFLOAD_LOAD_EVENT_WAIT`, on);
3. with `ATOM_OFFLOAD_LOAD_WAIT_HOLD` (on by default, `0` turns it off): holds
   the step for the loads it started while holding pays
   (`LoadWaitState.budget_s` over `load_wait_tradeoff`), woken by the
   doorbell, ending as soon as every started load landed. The hold delays
   every DP peer at the forward collective; the bound charges that through
   `cost * dp_size`, never exceeds one tick, and is 0 while any rank of the
   DP group has a running decode (`DPEngineCoreProc.dp_group_decoding`,
   carried on the existing per-step `_sync_dp_state` reduction).

With `ATOM_OFFLOAD_MIDFORWARD_LOAD` (off by default) it also starts loads while
a forward runs (`OffloadLoadWait._midforward_pass`): a request that arrives
during a forward then has its load in flight, or landed, when the next step
begins, instead of started there.

Installed only for a KV connector whose offload tier loads early
(`supports_early_load`: Mooncake Store); other connectors get no hook. No
collective runs here and the step count is unchanged, so DP lockstep holds.
"""

from __future__ import annotations

import logging
import time

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.types import (
    connector_metadata_has_work,
    kv_config_has_producer,
)
from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.model_engine.sequence import SequenceStatus, get_exit_sequence
from atom.utils import envs

logger = logging.getLogger("atom")


class LoadWaitState:
    """The load wait's inputs and counters.

    `tick_s` is the wall time of the last forward this engine ran, a DP
    dummy forward included (`OffloadLoadWait.on_forward_done`): the group's
    step cadence the waits are measured against, not this rank's last real
    (often long prefill) forward. 0 until a forward ran, so a cold engine
    never waits.
    """

    LOG_INTERVAL_S = 60.0

    def __init__(self, dp_size: int) -> None:
        self.dp_size = max(1, int(dp_size))
        self.tick_s = 0.0
        self._last_log = time.monotonic()
        # Logged only with the no-HOL hold (`OffloadLoadWait.no_hol`).
        self.log_no_hol = False
        # No-HOL hold: smoothed start-to-landing time of a tier load, from the
        # landings seen while holding (None until the first one).
        self.load_lat_s = None
        self._reset()

    def budget_s(self, gain: int, cost: int, *, group_decoding: bool = False) -> float:
        """How long holding this step for `gain` loading requests is worth.

        Each request that lands in time prefills one forward (`tick_s`) earlier;
        each of the `cost` requests the step carries anyway is delayed by the
        hold, and under DP so are the peers' (the forward is a collective, and
        the router keeps the ranks alike, so the group carries about `dp_size`
        times this rank's count). The hold pays while it stays under
        `tick_s * gain / (cost * dp_size)`, and it is never longer than one
        tick: past that the request is no later than without the hold.

        `group_decoding`: some rank of the DP group has a running decode
        (`DPEngineCoreProc.dp_group_decoding`, reduced on the per-step state
        sync). The hold would add to that decode's ITL at the next forward
        collective, and this rank cannot count it, so nothing is worth
        holding: 0. Without DP the engine's own decode stops the pre-phase
        (`prestart_tier_loads`) before any hold.
        """
        if gain <= 0 or self.tick_s <= 0.0 or group_decoding:
            return 0.0
        return min(self.tick_s, self.tick_s * gain / (max(1, cost) * self.dp_size))

    def _reset(self) -> None:
        self.steps = 0  # steps that started at least one load ahead of schedule()
        self.loads = 0  # loads started ahead of schedule()
        self.midforward = 0  # loads started while a forward ran
        self.passes = 0  # passes run while a forward ran
        self.late = 0  # of those, ended after the forward's reply had arrived
        self.fresh = 0  # answers fetched before schedule() for a doorbell
        self.skipped = 0  # hold on: steps with nothing worth holding for
        self.waits = 0  # hold on: steps that held
        self.landed = 0  # held-for loads that landed (done or failed) in time
        self.timed_out = 0  # held-for loads still in flight at the bound
        self.wakes = 0  # doorbells taken while holding
        self.wait_s = 0.0
        self.max_wait_s = 0.0
        self.budget_total_s = 0.0
        # No-HOL hold: loads in flight not waited for because this tick could
        # not admit them anyway, admittable ones not waited for because their
        # expected landing is past the bound, holds it shortened or skipped.
        self.nohol_not_admittable = 0
        self.nohol_late = 0
        self.nohol_spared = 0

    def note_wait(
        self, landed: int, timed_out: int, waited_s: float, budget_s: float
    ) -> None:
        self.waits += 1
        self.landed += landed
        self.timed_out += timed_out
        self.wait_s += waited_s
        self.max_wait_s = max(self.max_wait_s, waited_s)
        self.budget_total_s += budget_s

    def maybe_log(self, label: str) -> None:
        now = time.monotonic()
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        if self.steps or self.fresh or self.passes:
            logger.info(
                "%s: [LOAD-WAIT] last %.0fs: steps=%d loads=%d midfwd=%d "
                "midfwd_passes=%d midfwd_late=%d fresh=%d "
                "skipped=%d waits=%d landed=%d timed_out=%d wakes=%d "
                "avg_wait=%.1fms max_wait=%.1fms avg_bound=%.1fms tick=%.1fms",
                label,
                now - self._last_log,
                self.steps,
                self.loads,
                self.midforward,
                self.passes,
                self.late,
                self.fresh,
                self.skipped,
                self.waits,
                self.landed,
                self.timed_out,
                self.wakes,
                1e3 * self.wait_s / self.waits if self.waits else 0.0,
                1e3 * self.max_wait_s,
                1e3 * self.budget_total_s / self.waits if self.waits else 0.0,
                1e3 * self.tick_s,
            )
            if self.log_no_hol:
                logger.info(
                    "%s: [LOAD-HOL] not_admittable=%d late=%d spared=%d "
                    "lat_ewma=%.1fms",
                    label,
                    self.nohol_not_admittable,
                    self.nohol_late,
                    self.nohol_spared,
                    1e3 * (self.load_lat_s or 0.0),
                )
        self._last_log = now
        self._reset()


# -- scheduler-side passes (read the scheduler; no state of their own on it) ----


def prestart_tier_loads(scheduler, *, during_forward: bool = False) -> list:
    """Run this tick's early tier load ahead of `schedule()` and return the
    requests it parked.

    Exactly the early load `Scheduler._schedule` runs (same lookup prefetch,
    same `_early_load_tier_prefixes`, same KV-pressure bounds), only earlier, so
    the loads can be shipped before the engine schedules. It *is* that tick's
    pass: the `schedule()` that follows skips its own
    (`EarlyLoadState.take_tick_pass`), so the per-tick bounds
    (`_EARLY_LOAD_PER_TICK`, retry and prune cadence) stay per step. State loads
    it queued are published now so a joint load leaves with the first metadata
    build.

    Not while a decode is running: this pass allocates, and a running decode's
    page reservation (`reserved_decode_blocks`) is installed only inside
    `_schedule()`. That is an ordering requirement, not a tuning choice; the
    pass inside `_schedule()`, behind the reservation, runs instead.

    `during_forward`: a pass between two ticks, on a P/D producer
    (`OffloadLoadWait._midforward_pass`). `running` then holds the forward's
    own batch, which a producer hands off instead of decoding, and a producer
    reserves no decode pages (no mixed scheduling), so nothing stops the pass.
    It is no tick: it counts none and leaves the next tick its own pass, so the
    retry and prune cadences keep their pace.
    """
    if not scheduler.waiting:
        return []
    if not during_forward and scheduler.has_running_decode():
        return []
    scheduler._prefetch_waiting_lookups()
    early_load = scheduler._early_load
    entries = early_load.entries
    before = set(entries)
    tick = early_load.tick
    early_load.mark_tick_pass_ran()
    parked = scheduler._early_load_tier_prefixes()
    if during_forward:
        early_load.tick = tick
        early_load.take_tick_pass()
    if not parked:
        return []
    started = [
        seq
        for seq_id, (seq, _) in entries.items()
        if seq_id not in before and seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    ]
    if started:
        scheduler._publish_state_loads()
    return started


def load_wait_tradeoff(scheduler, loading: list) -> tuple[int, int]:
    """(gain, cost) of holding this tick's forward for the tier loads of
    `loading`.

    gain: requests of `loading` still in flight that this tick could admit if
    their load landed now -- a free request slot each, and the prefill ahead of
    them in `waiting` order (partial prefills, then admittable waiters with the
    router's cached-prefix estimate) leaves token budget. Each one that lands
    in time prefills one forward earlier.

    cost: requests this tick's forward carries anyway -- everything in
    `running` (partial prefills and decodes) plus the admittable waiters that
    fit ahead of the last admittable target. Each one is delayed by whatever
    the engine waits. Requests further back are delayed too, but the next
    forward no longer has to carry the loaded prefill, which hands them that
    capacity back; to first order the two cancel, so they are not counted.

    Pure: no allocation, no collective, no state change. Best effort like the
    delayer's fill signal; a wrong count costs at most the bounded wait or one
    step of latency, never correctness.
    """
    gain, cost = load_wait_targets(scheduler, loading)
    return len(gain), cost


def load_wait_targets(scheduler, loading: list) -> tuple[list, int]:
    """`load_wait_tradeoff` with its gain as the requests themselves: those of
    `loading` still in flight that this tick could admit if their load landed
    now, in `waiting` order."""
    targets = {id(seq) for seq in loading if scheduler._still_loading(seq)}
    cost = len(scheduler.running)
    slots = scheduler.max_num_seqs - len(scheduler.running)
    if not targets or slots <= 0:
        return [], cost
    budget = scheduler.max_num_batched_tokens
    ahead = scheduler._partial_prefill_remaining_tokens()
    gain = []
    carried = 0  # admittable non-target waiters seen so far
    for seq in scheduler.waiting:
        if ahead >= budget or slots <= 0:
            break
        if id(seq) in targets:
            gain.append(seq)
            slots -= 1
            cost += carried
            carried = 0
            ahead += scheduler.pending_prefill_tokens(seq)
            targets.discard(id(seq))
            if not targets:
                break
        elif scheduler._is_admittable_prefill(seq):
            carried += 1
            slots -= 1
            ahead += scheduler.pending_prefill_tokens(seq, estimate=True)
    return gain, cost


# -- the engine step hook ----------------------------------------------------------


class OffloadLoadWait:
    """Engine step hook (`EngineCore.step_hooks`): `before_schedule` ahead of
    every `schedule()`, `on_forward_done` after every forward (real or DP
    dummy).

    Reads the engine it serves (`scheduler`, `runner_mgr`, `label`, the KV
    progress event, `_collect_kv_transfer_progress` and, under DP,
    `dp_group_decoding`) and keeps everything else here.
    """

    def __init__(
        self, engine, dp_size: int, *, hold: bool, no_hol: bool = False
    ) -> None:
        self._engine = engine
        self.hold = hold
        self.state = LoadWaitState(dp_size)
        # `ATOM_STORE_HOLD_NO_HOL` (with the hold on): the hold waits only for
        # loads that this tick could admit and that are expected to land within
        # its bound; see `_hold_no_hol`.
        self.no_hol = bool(hold and no_hol)
        self.state.log_no_hol = self.no_hol
        # No-HOL hold: seq id -> (seq, when this hook started its load). Only
        # requests still loading stay (pruned each step).
        self._load_started: dict = {}
        # In this process a doorbell is rung by the doorbell channel's listener
        # when a worker rings (`progress_doorbell.serve`) and by a Store lease
        # renewal that finished or timed out (`AsyncStoreLookup.renew_async`).
        # Either sets the engine's KV progress event; the ring count tells a
        # ring from the event's other wakes (an answer's arrival, a request).
        progress_doorbell.install(engine._wake_event.set, coalesce=False)
        self._seen_rings = progress_doorbell.rings()
        # When the completion query now outstanding was requested; -inf when
        # it was requested outside this hook (taken as before any doorbell).
        self._asked_at = float("-inf")
        # Requests whose loads the last forward's passes started.
        self._midforward: list = []

    # -- hooks ---------------------------------------------------------------

    def on_forward_done(self, seconds: float) -> None:
        self.state.tick_s = seconds

    def before_schedule(self) -> None:
        engine = self._engine
        scheduler = engine.scheduler
        state = self.state
        self._asked_at = float("-inf")
        own = prestart_tier_loads(scheduler)
        # Loads started while the last forward ran and still in flight are
        # held for like this step's own.
        started = own + [s for s in self._midforward if scheduler._still_loading(s)]
        self._midforward.clear()
        if self.no_hol:
            self._note_started(own, time.monotonic())
        held = False
        if started:
            if own:
                self._ship_connector_meta()
                state.steps += 1
                state.loads += len(own)
            if self.no_hol:
                held = self._hold_no_hol(started)
            elif self.hold:
                budget = state.budget_s(
                    *load_wait_tradeoff(scheduler, started),
                    group_decoding=getattr(engine, "dp_group_decoding", False),
                )
                if budget > 0.0:
                    t0 = time.monotonic()
                    pending = self._wait_for_loads(started, t0 + budget)
                    state.note_wait(
                        len(started) - pending, pending, time.monotonic() - t0, budget
                    )
                    held = True
                else:
                    state.skipped += 1
        if not held:
            self._fetch_fresh_answer()
        state.maybe_log(engine.label)

    # -- while a forward runs --------------------------------------------------

    def start_loads_during_forwards(self, config) -> bool:
        """`ATOM_OFFLOAD_MIDFORWARD_LOAD`: have `_midforward_pass` run each
        time a tier lookup answers while the engine waits for a forward. False
        where it cannot: an engine that decodes (only a P/D producer's running
        batch is known to need no pages later), pipeline parallelism, TP ranks
        on another node (no side channel to them), a state offload tier (its
        loads go with a step's metadata)."""
        engine = self._engine
        mgr = engine.runner_mgr
        if not kv_config_has_producer(config.kv_transfer_config):
            why = "the engine is not a P/D producer"
        elif config.pipeline_parallel_size > 1:
            why = "pipeline parallelism"
        elif not mgr.side_kv_sockets:
            why = "TP ranks on another node have no side channel"
        elif engine.scheduler.block_manager.state_offload is not None:
            why = "a state offload tier"
        else:
            mgr.while_forward = self._midforward_pass
            async_lookup.on_answer = mgr.wake
            return True
        logger.warning(
            "%s: ATOM_OFFLOAD_MIDFORWARD_LOAD is set but stays off: %s",
            engine.label,
            why,
        )
        return False

    def _midforward_pass(self) -> None:
        """On the engine thread, idle until the forward's reply: take the
        requests that arrived, start the tier loads whose lookups answered and
        send them to the workers' side channel, where they run beside the
        forward. Otherwise such a load starts at the next step, after the whole
        forward, and mostly misses that step's hold too.

        Nothing the running batch uses is touched: nothing is scheduled, and a
        load writes only the blocks it was just given. Rank-local, no
        collective. A pass that is still running when the forward replies
        delays that reply's read, and with it the DP peers' next step: those
        are counted (`midfwd_late`).
        """
        engine = self._engine
        scheduler = engine.scheduler
        state = self.state
        if engine.pull_and_process_input_queue():
            # The exit request is the engine loop's to act on.
            engine.input_queue.put_nowait([get_exit_sequence()])
        started = prestart_tier_loads(scheduler, during_forward=True)
        if started:
            meta = scheduler.kv_connector.build_load_meta()
            if connector_metadata_has_work(meta):
                engine.runner_mgr.send_side_kv(meta)
            self._midforward += started
            state.midforward += len(started)
            if self.no_hol:
                self._note_started(started, time.monotonic())
        state.passes += 1
        state.late += engine.runner_mgr.reply_arrived()

    # -- no-HOL hold (ATOM_STORE_HOLD_NO_HOL) --------------------------------------

    # A load older than this many smoothed load times is a straggler: its
    # landing cannot be predicted, so the hold does not wait for it.
    STRAGGLER_LATS = 2.0
    # Weight of a new sample in the smoothed load time.
    LAT_ALPHA = 0.1

    def _note_started(self, seqs: list, now: float) -> None:
        """Track the loads of `seqs` from `now`; drop requests no longer
        loading (landed, failed, aborted or resolved)."""
        tracked = self._load_started
        still_loading = self._engine.scheduler._still_loading
        lat = self.state.load_lat_s
        for seq_id, (seq, t_start) in list(tracked.items()):
            if not still_loading(seq):
                del tracked[seq_id]
                # Landed outside a hold: `now - t_start` bounds its load time
                # from above, so it may only lower the estimate. Without it an
                # estimate raised past the bound would stop every hold, and
                # with it the only samples that could bring it back down.
                if lat is not None and now - t_start < lat:
                    self._note_lat(now - t_start)
                    lat = self.state.load_lat_s
        for seq in seqs:
            tracked.setdefault(seq.id, (seq, now))

    def _note_lat(self, sample_s: float) -> None:
        state = self.state
        if state.load_lat_s is None:
            state.load_lat_s = sample_s
        else:
            state.load_lat_s += self.LAT_ALPHA * (sample_s - state.load_lat_s)

    def _hold_no_hol(self, started: list) -> bool:
        """The hold without head-of-line blocking; returns whether it held.

        `schedule()` already walks past a request whose early load is in
        flight (Phase 2 keeps its place and admits the ready requests behind
        it), so within a step nothing in flight blocks the requests after it.
        What still does is the hold: it waits until every started load landed
        or its bound ran out, so one load that cannot make it -- one this tick
        could not admit anyway (no slot or token budget left ahead of it), or a
        straggler -- keeps every ready request of the rank, and through the
        forward collective of the DP group, waiting until the bound.

        Here the hold waits only for the loads it can gain from: the targets
        `load_wait_targets` counts (admittable this tick) whose expected
        landing -- start plus the smoothed load time, from landings seen while
        holding -- falls within the bound. A target older than
        `STRAGGLER_LATS` smoothed load times is not waited for. The bound is
        the regular one (`LoadWaitState.budget_s`) for the targets kept. The
        others are not held for and are admitted at the first step after they
        land, ahead of other waiters (`_prioritize_ready_remote_kv_requests`),
        exactly as a load that missed the regular bound.

        Nothing here allocates, frees or reorders.
        """
        engine = self._engine
        scheduler = engine.scheduler
        state = self.state
        tracked = self._load_started
        now = time.monotonic()
        for seq in started:  # started before tracking could see it
            tracked.setdefault(seq.id, (seq, now))
        inflight = [s for s in started if scheduler._still_loading(s)]
        targets, cost = load_wait_targets(scheduler, inflight)
        state.nohol_not_admittable += len(inflight) - len(targets)
        group_decoding = getattr(engine, "dp_group_decoding", False)
        budget = state.budget_s(len(targets), cost, group_decoding=group_decoding)
        lat = state.load_lat_s
        if budget > 0.0 and lat is not None:
            deadline = now + budget
            kept = []
            for seq in targets:
                t_start = tracked[seq.id][1]
                age = now - t_start
                if age <= self.STRAGGLER_LATS * lat and t_start + lat <= deadline:
                    kept.append(seq)
            state.nohol_late += len(targets) - len(kept)
            if len(kept) < len(targets):
                targets = kept
                budget = state.budget_s(
                    len(targets), cost, group_decoding=group_decoding
                )
        if len(targets) < len(inflight):
            state.nohol_spared += 1
        if budget <= 0.0 or not targets:
            state.skipped += 1
            return False
        t0 = time.monotonic()
        deadline = t0 + budget

        def landed(seq, at):
            entry = tracked.get(seq.id)
            if entry is not None:
                self._note_lat(at - entry[1])

        pending = self._wait_for_loads(targets, deadline, on_land=landed)
        end = time.monotonic()
        for seq in targets:
            if scheduler._still_loading(seq):
                # Censored: it takes at least this long.
                self._note_lat(end - tracked[seq.id][1])
        state.note_wait(len(targets) - pending, pending, end - t0, budget)
        return True

    # -- internals -------------------------------------------------------------

    def _ship_connector_meta(self) -> None:
        """Dispatch whatever loads the connector releases now, outside a batch
        (the loads the pre-phase started; with `ATOM_STORE_ASYNC_RENEW`, a load
        whose lease renewal just finished). No RPC when there is nothing."""
        engine = self._engine
        meta = engine.scheduler.kv_connector.build_connector_meta()
        if connector_metadata_has_work(meta):
            engine.runner_mgr.call_func("process_kvconnector_output", meta)

    def _unread_doorbell(self) -> bool:
        return progress_doorbell.rings() != self._seen_rings

    def _take_doorbell(self) -> float:
        """Mark every ring so far read; returns when (engine clock)."""
        self._seen_rings = progress_doorbell.rings()
        return time.monotonic()

    def _collect_answer_after(self, rung_at: float) -> tuple[bool, bool]:
        """Apply the outstanding completion answer if it is in (which requests
        the next) and ship what it released. Returns `(answered, fresh)`:
        an answer was applied, and it was requested after `rung_at`, so it
        holds the completion that rang. An older answer can still have landed
        loads (it may hold completions that rang before or with this ring)."""
        engine = self._engine
        asked_at = self._asked_at
        now = time.monotonic()
        answered = engine._collect_kv_transfer_progress() is not None
        if answered:
            # The next query went out inside that call, so not before `now`.
            self._asked_at = now
        # A load parked on its lease renewal leaves as soon as it is free.
        self._ship_connector_meta()
        return answered, answered and asked_at >= rung_at

    def _fetch_fresh_answer(self) -> None:
        """A load ended since the last answer (an unread doorbell): fetch one
        answer requested after that ring, so this `schedule()` sees it. Waits
        for the query's round trip only, bounded by one tick; a cold engine
        (no forward yet) leaves the ring for the next step."""
        if not self._unread_doorbell() or self.state.tick_s <= 0.0:
            return
        event = self._engine._wake_event
        rung_at = self._take_doorbell()
        deadline = rung_at + self.state.tick_s
        self.state.fresh += 1
        while True:
            # Cleared before the poll: an answer arriving after it wakes the wait.
            event.clear()
            if self._collect_answer_after(rung_at)[1]:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            event.wait(remaining)

    def _wait_for_loads(self, loading, deadline: float, on_land=None) -> int:
        """Block until every request of `loading` stopped loading or `deadline`;
        returns how many still load. Woken by events only: the KV doorbell (a
        load job ended on a worker, or a lease renewal here finished or reached
        its timeout unfinished) and the arrival of a completion answer."""
        engine = self._engine
        scheduler = engine.scheduler
        event = engine._wake_event
        # When the last unread doorbell was taken: an answer requested after it
        # holds the completion that rang it. None: no unread doorbell.
        rung_at = None
        watch = list(loading) if on_land is not None else []
        while True:
            pending = sum(1 for seq in loading if scheduler._still_loading(seq))
            now = time.monotonic()
            if watch:
                # `on_land(seq, now)`: when the hold saw each load stop.
                for seq in [s for s in watch if not scheduler._still_loading(s)]:
                    watch.remove(seq)
                    on_land(seq, now)
            if not pending or now >= deadline:
                return pending
            if rung_at is None:
                if not self._unread_doorbell():
                    # Any other wake (an answer, a request) is not a ring.
                    event.clear()
                    if not self._unread_doorbell():
                        event.wait(deadline - now)
                    continue
                rung_at = self._take_doorbell()
                self.state.wakes += 1
            # Cleared before the poll: an answer arriving after it wakes the wait.
            event.clear()
            answered, fresh = self._collect_answer_after(rung_at)
            if fresh:
                rung_at = None
                continue
            if answered:
                # An answer requested before the ring can already hold every
                # started load's completion: re-check `pending` before waiting
                # for the next one (one query round trip). The ring stays
                # unread until a fresh answer, so a load still pending is
                # waited for exactly as before.
                continue
            # The outstanding answer (or the one just requested) is still out.
            event.wait(max(0.0, deadline - time.monotonic()))


def load_wait_hook(engine, config) -> OffloadLoadWait | None:
    """The offload load wait for `engine`, or None where the deployment has no
    KV progress doorbell (`progress_doorbell.enabled`: the wait is off,
    `ATOM_OFFLOAD_LOAD_EVENT_WAIT=0`, or no offload tier loads early -- no
    connector, a P/D-only connector, dense or DSV4 offload): the same decision
    the engine's channel and its workers' load pools take."""
    if not progress_doorbell.enabled(config):
        if envs.ATOM_OFFLOAD_MIDFORWARD_LOAD:
            logger.warning(
                "%s: ATOM_OFFLOAD_MIDFORWARD_LOAD is set but stays off: no "
                "offload load wait (ATOM_OFFLOAD_LOAD_EVENT_WAIT=0, or no "
                "offload tier that loads early)",
                engine.label,
            )
        return None
    hook = OffloadLoadWait(
        engine,
        config.parallel_config.data_parallel_size,
        hold=envs.ATOM_OFFLOAD_LOAD_WAIT_HOLD,
        no_hol=envs.ATOM_STORE_HOLD_NO_HOL,
    )
    if envs.ATOM_OFFLOAD_MIDFORWARD_LOAD:
        hook.start_loads_during_forwards(config)
    return hook
