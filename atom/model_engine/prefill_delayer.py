"""
PrefillDelayer — local TP or cross-DP prefill coalescing for ATOM.

Purpose
-------
Under DP-attention each rank schedules independently. Left alone, ranks fire
many prefill forwards that each carry only a handful of tokens (a short fresh
prompt, or the small tail chunk of a chunked prefill). Every prefill forward
has ~fixed cost (kernel launch, pad-to-shape, the lockstep MoE all-to-all), so a
forward carrying 500 of a 16384-token budget wastes ~97% of that forward.

The delayer has two related jobs: **hold back prefill admission until the
accumulated prefill is worth a forward, then release** — Nagle's algorithm for
prefill — and optionally protect a fixed number of decode passes after every
prefill-only forward. While it holds, decode keeps running. Coalescing hold episodes are
bounded; the decode interval, backlog, and execution add to observed TTFT.

Single-rank / TP-only mode
--------------------------
With ``is_local`` (``dp_size=1`` and ``cpu_group=None``) the delayer runs the same coalescer
locally and skips the cross-rank ``all_reduce`` — a single scheduler drives all
TP workers, so there is no cross-rank phase to align. Only the batching value
remains (fill / stall / ttft / kv bounds decide FIRE/HOLD from this rank's own
counts); the ``n_prefillable < dp_size`` alignment gate is vacuous.
EngineCore opts TP/DCP into this mode when DP=1, PP=1, the master switch is
on, and ``ATOM_PREFILL_DECODE_INTERVAL > 0``. During local decode protection,
``protects_decode`` lets the scheduler skip the prefillable probe and queue-age
scans (an active initial ramp still probes its own fill).
The interval precedes all coalescing bounds, including ``max_queue_ms``; those
bounds do not impose a hard end-to-end TTFT limit.

It is NOT about mixing prefill+decode in one forward. It DOES preserve cross-DP
phase alignment: it only releases when every rank is prefill-ready (so all ranks
enter prefill together and the MoE collective stays aligned) or blocked (it has
waiting work whose head cannot be admitted, which no wait changes; it runs a
dummy prefill beside its peers and adds no pending tokens), except when a
must-fire bound forces release regardless, the group's work stops changing
(stall), or the cost gate measures that waiting longer no longer pays
off. Pending-token probes are capped per rank, so a flat pending sum alone is
not "no more work": the stall count also restarts when a rank becomes (or stops
being) prefillable or a request arrives anywhere in the group. Nor does stall
release an unaligned group while every rank without prefill will finish a
decode, and so free a slot for its next request, within the TTFT bound: under a
closed loop that rank aligns then, however quiet the group is meanwhile.

Decision (evaluated every tick, on every rank, in lockstep)
-----------------------------------------------------------
Each rank reports local state; a single cpu ``all_reduce(SUM)`` reduces it; then
every rank computes the SAME FIRE/HOLD from the reduced values:

  n_prefillable   = #ranks with admittable prefill (SUM of a 0/1 flag)
  n_blocked       = #ranks with waiting work whose head cannot be admitted
                    (no KV for it, or its remote KV still loading)
  n_unreachable   = #ranks with neither, whose next decode completion (the
                    slot a new request would fill) lies past the hold's TTFT
                    bound, or that run no decode
  G_pending       = total pending prefill tokens across prefillable ranks
                    (fresh + partial remaining, each capped at the budget)
  G_running_dec   = total decode seqs across ranks
  G_arrived       = requests added across ranks since the previous tick
  any_kv_high     = any prefillable rank at/above the KV watermark
  any_kv_low      = any prefillable rank below the low KV watermark
  any_partial     = any rank mid-chunked-prefill
  any_prefill_ran = any rank completed a prefill forward on the previous tick
  any_prefill_only_ran = any such forward carried no decode rows
  n_full          = #prefillable ranks reporting a full chunk (initial ramp only):
                    admission's probe counts a fresh request into a free seq
                    slot and fills target_fill of a prefill chunk, or stops
                    because the batch budget cannot take the next request

  if any_prefill_only_ran:                         arm decode interval
  # -- initial ramp (armed only), ahead of every admit policy (see below) --
  if G_running_dec == 0:                          re-arm the initial ramp
  elif n_full < dp_size or any_kv_high:           end the initial ramp
  if the initial ramp is on and n_full == dp_size: FIRE  # every rank full
  if post-prefill decode interval is active and decode exists:
      stall = 0 if the group's work changed;      HOLD
  if n_prefillable == 0:                          FIRE   # nothing to do (vacuous)
  # -- must-fire bounds (release even if unaligned / underfilled) --
  if G_running_dec == 0:                          FIRE   # no decode to hide the wait behind
  if any_kv_high or any_kv_low:                   FIRE   # KV pressure / starvation
  if any_queue_hot:                             FIRE   # queue age bound
  if hold_ticks >= ttft_max_ticks:                FIRE   # TTFT bound
  # -- prefill_admit_policy adaptive (see below) --
  if adaptive:                                    rent-or-buy FIRE / HOLD
  if any_partial and hold_ticks >= partial_max_ticks: FIRE  # partial holds KV — tight bound
  # -- adaptive give-up: the group's work stopped changing --
  if G_pending > prev_G_pending or n_prefillable != prev_n_prefillable
     or G_arrived > 0:                            stall = 0
  else:                                           stall += 1
  # -- alignment gate: hold while some rank lacks prefill and could take
  #    some (anti-skew); a blocked rank waits on its own decode, not on us --
  if n_prefillable + n_blocked < dp_size:
      if n_unreachable > 0:  # waiting may not align the group in time
          if stall >= stall_ticks:                FIRE
          stall_us = G_running_dec * max(rank cost) * t_prefill  # unaligned
          if cost_gate and (arrival rate on ranks without prefill * stall_us
                            < G_waiting or hold_cost >= stall_us):
                                                  FIRE   # wait can't pay off
          hold_cost += G_waiting * t_decode
      HOLD
  # -- goal: fire once the aggregate fills a worthwhile forward --
  G_prefill_budget = sum(prefill budgets on prefillable ranks)
  fill = G_pending / G_prefill_budget if G_prefill_budget > 0 else 1.0
  if fill >= target_fill:                         FIRE
  if stall >= stall_ticks:                        FIRE
  HOLD

Initial ramp
------------
With ``prefill_ramp`` (``ATOM_PREFILL_INITIAL_RAMP``) and a positive decode
interval or the adaptive policy, the only rules that hold prefill back, the ramp
starts armed and fires on every decision while every rank reports
a full chunk and KV is below the high watermark: the same as a decode interval
of 0 (and no adaptive wait) until the seq slots or the KV fill. A full chunk
is admission's own probe counting at least one fresh request into a free seq
slot and filling ``target_fill`` of a prefill chunk, or stopping because the
batch budget cannot take the next request. One rank that cannot, e.g. a drained
rank, a saturated one with no free seq slot, or one whose only work is a long
prompt's partial, ends the ramp for the whole group once the group has decode.
It stays off until the group has no decode
(``G_running_dec == 0``), which re-arms it.

Why SUM (not MAX)
-----------------
A MAX ("fire as soon as the busiest rank is ready") drags quiet ranks into
firing tiny prefills. A SUM/aggregate-fill target holds until the forward is
collectively worthwhile, so quiet ranks keep accumulating during the hold and
fire larger when release finally happens. Under-balanced load a quiet rank still
fires smaller — that is a request-routing problem, out of scope here.

Cross-DP comms
--------------
Single ``all_reduce(SUM)`` over a 14-int64 cpu buffer (gloo-safe). Booleans are
encoded as 0/1 and read back as ``sum > 0`` (logical OR). All timing is
tick-based (``hold_ticks``), which is deterministic across ranks — no per-rank
wall-clock, so ranks never diverge on a timeout boundary. The cost gate's step
times (t_decode a decode step, t_prefill a prefill step per unit of chunk cost)
are per-rank wall-clock averages, but they cross the collective and every rank
decides on their identical means. Fail-open on a
collective error (a peer dying should not crash schedule()); the guarded
DP-state barrier drives shutdown.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

_DEBUG = os.environ.get("ATOM_PREFILL_DELAYER_DEBUG", "0").lower() in ("1", "true")
# weight of a new sample in the cost gate's step-time moving averages
_STEP_EMA_WEIGHT = 0.2
# The reduce buffer: these fixed slots, each rank's prefill cost, then the cost
# gate's `_Gate` (`PrefillDelayer.__init__`).
_FIXED_SLOTS = 14


class _Gate(NamedTuple):
    """The cost gate's slots, each SUM-reduced across the group."""

    waiting_requests: int
    decode_tick_us: int
    prefill_ps_per_cost: int
    timed_ranks: int
    arrivals_per_ks: int


def _ema(avg: float, sample: float) -> float:
    return sample if avg <= 0 else avg + _STEP_EMA_WEIGHT * (sample - avg)


# --------------------------------------------------------------------------
# --prefill-admit-policy adaptive  (default "interval" keeps the legacy behavior)
#
# Replaces the fixed post-prefill decode interval (ATOM_PREFILL_DECODE_INTERVAL)
# and the fill/stall coalescer with a rent-or-buy (EOQ) rule derived from
# measured step costs:
#
#   decode tick   T_d(b) = T0 + c*b      (b = decode seqs per rank)
#   prefill step  P(n)   = A  + k*n      (n = largest per-rank prefill tokens)
#
# A held request costs alpha*T0/T_d decode tokens per tick (the marginal
# throughput of one more seq in the batch); a prefill forward's fixed part A
# costs A*alpha*B/T_d tokens (all B decode seqs stall; the per-token part k*n is
# work that must be done whatever the batching). Firing once the accumulated
# holding cost reaches the fixed cost -- sum over held ticks of W_t*T0 >= A*B --
# is the EOQ optimum for a steadily growing queue and 2-competitive otherwise.
# alpha (accepted tokens per seq per step) and T_d cancel. No interval to tune:
# a faster prefill (smaller A) or a costlier decode seq (smaller T0 share) fires
# sooner, and vice versa.
#
# Lockstep: every rank fits T0 and A locally from its own step clock; the fits
# and the per-tick waiting counts ride the existing SUM all_reduce, and every
# rank decides from the identical reduced means.
# --------------------------------------------------------------------------
# --prefill-admit-policy values; Config and the CLI take them from here.
PREFILL_ADMIT_POLICIES = ("interval", "adaptive")
# decode / prefill fit half-lives in samples, and identifiability guards
_DEC_HALF_LIFE = 2000.0
_PF_HALF_LIFE = 200.0
_DEC_MIN_N = 64
_PF_MIN_N = 8
_PF_MIN_CV = 0.05
# prior fixed prefill cost while the prefill fit is not identifiable: share of
# a mean prefill step
_PF_A_PRIOR = 0.25
# fixed slots: W_eff, T0 (us), A (us), fitted ranks; then dp_size one-hot slots
# of each rank's prefill tokens executed on the previous tick
_ADAPT_FIXED = 4
# Every estimate is bounded; an intercept extrapolation of T_d(b) over the
# narrow batch range seen in serving (b ~ 300-400 total) drifted toward 0 under
# load (13 ms -> 2-5 ms) and stretched the cycle to 30-41 ticks (-4.6% thr,
# TTFT 2.7x vs interval 24), so:
#   T0 = _T0_FRAC * EMA mean decode step                 (no extrapolation)
#   A  = prefill-fit intercept clamped to [_A_MIN_FRAC, _A_MAX_FRAC] * mean
#        prefill step
#   FIRE on the n-th decision since the last FIRE (n-1 held ticks) once
#   regret >= A*B and n >= _MIN_TICKS, or once n >= the TTFT cap
#   _MAX_HOLD_MS / mean decode step (600 ms ~ 24 at ~25 ms/tick), clamped to
#   [_MIN_TICKS, _TICKS_CAP].
# Tuned on DSV4.1 DEP4 8k/1k; not meant to be tuned per deployment.
_T0_FRAC = 0.75
_A_MIN_FRAC = 0.3
_A_MAX_FRAC = 1.5
_MAX_HOLD_MS = 600.0
_MIN_TICKS = 4
_TICKS_CAP = 200
# cap before the decode mean is known (cold start)
_COLD_MAX_TICKS = 24


class _EwFit:
    """Exponentially weighted least squares fit of y = a + b*x."""

    __slots__ = ("decay", "n", "sw", "sx", "sxx", "sxy", "sy")

    def __init__(self, half_life: float):
        self.decay = 0.5 ** (1.0 / half_life)
        self.n = 0
        self.sw = self.sx = self.sy = self.sxx = self.sxy = 0.0

    def add(self, x: float, y: float) -> None:
        d = self.decay
        self.n += 1
        self.sw = self.sw * d + 1.0
        self.sx = self.sx * d + x
        self.sy = self.sy * d + y
        self.sxx = self.sxx * d + x * x
        self.sxy = self.sxy * d + x * y

    def mean_y(self) -> float:
        return self.sy / self.sw if self.sw > 0 else 0.0

    def fit(self, min_n: int, min_cv: float):
        """(intercept, slope, mean_x, mean_y), or None if not identifiable."""
        if self.n < min_n or self.sw <= 0:
            return None
        mx = self.sx / self.sw
        my = self.sy / self.sw
        vxx = self.sxx / self.sw - mx * mx
        if mx <= 0 or vxx <= (min_cv * mx) ** 2:
            return None
        slope = (self.sxy / self.sw - mx * my) / vxx
        return my - slope * mx, slope, mx, my


class PrefillDecision(NamedTuple):
    """One lockstep decision, alike on every rank: whether prefill may be
    admitted this tick, and how many ranks of the group have prefill to admit."""

    allow: bool
    prefillable_ranks: int


class PrefillProbe(NamedTuple):
    """What the scheduler's admission probe counts this tick: whether this
    rank has prefill to admit, the tokens of its next chunk, the fresh requests
    it counted into free seq slots, and whether it stopped because the batch
    budget could not take the next request."""

    prefillable: bool
    tokens: int
    fresh: int
    budget_stopped: bool


class PrefillDelayer:
    __slots__ = (
        "_adapt_at",
        "_adapt_dec_fit",
        "_adapt_last_tokens",
        "_adapt_pf_fit",
        "_adapt_prev_dec_per_rank",
        "_adapt_regret",
        "_adapt_thr_last",
        "_arrival_gap_s",
        "_clock",
        "_cost_gate",
        "_cost_slots",
        "_decode_interval_remaining",
        "_decode_tick_us",
        "_fired_cost",
        "_first",
        "_gate_at",
        "_hold_cost_us",
        "_hold_ticks",
        "_last_arrival_s",
        "_last_call_s",
        "_prefill_executed_since_last_decision",
        "_prefill_only_since_last_decision",
        "_prefill_ps_per_cost",
        "_prev_pending",
        "_prev_prefillable",
        "_prev_running_dec",
        # buffer / episode state
        "_ramp_done",
        "_ramp_free_slots",
        "_ramp_probe",
        "_ramp_read_kv_usage",
        "_rank",
        "_reduce_buf",
        "_reduce_np",
        "_stall_count",
        "_stat_adapt_cycles",
        "_stat_adapt_hold_ticks",
        "_stat_fire_adaptcap",
        "_stat_fire_adaptive",
        # stats
        "_stat_fire_cost",
        "_stat_fire_fill",
        "_stat_fire_kv",
        "_stat_fire_nodecode",
        "_stat_fire_partial",
        "_stat_fire_queue_ms",
        "_stat_fire_ramp",
        "_stat_fire_stall",
        "_stat_fire_ttft",
        "_stat_fire_vacuous",
        "_stat_hold",
        "_stat_hold_decode_interval",
        "_stat_log_every",
        "admit_policy",
        "cpu_group",
        "dp_size",
        "kv_high_watermark",
        "max_queue_ms",
        "partial_max_ticks",
        "prefill_decode_interval",
        "prefill_ramp",
        "rank_prefill_costs",
        "stall_ticks",
        "target_fill",
        "token_usage_low_watermark",
        "ttft_max_ticks",
    )

    def __init__(
        self,
        dp_size: int,
        cpu_group,
        max_num_batched_tokens: int,
        target_fill: float = 0.9,
        ttft_max_ticks: int = 200,
        partial_max_ticks: int = 100,
        stall_ticks: int = 10,
        kv_high_watermark: float = 0.9,
        token_usage_low_watermark: float | None = None,
        max_queue_ms: float | None = None,
        prefill_decode_interval: int = 0,
        prefill_ramp: bool = False,
        exchange_prefill_costs: bool = False,
        cost_gate: bool = False,
        clock=time.perf_counter,
        admit_policy: str = "interval",
    ):
        if dp_size > 1 and cpu_group is None:
            raise ValueError("Cross-DP prefill coalescing requires a CPU group")
        self.dp_size = dp_size
        self.cpu_group = cpu_group

        # target_fill is the fraction of a full prefill batch that must be
        # accumulated (across prefillable ranks) before we release. Must be in
        # (0, 1]: <= 0 would fire every tick (no coalescing); > 1 is unreachable
        # (fill is capped at 1) and would degrade to stall/timeout-only. Clamp.
        if target_fill <= 0.0:
            logger.warning(
                f"target_fill={target_fill} <= 0 disables coalescing "
                "(fires every tick); clamping to a small positive 0.05."
            )
            target_fill = 0.05
        elif target_fill > 1.0:
            logger.warning(
                f"target_fill={target_fill} > 1.0 is unreachable (fill is capped "
                "at 1.0); clamping to 1.0."
            )
            target_fill = 1.0
        self.target_fill = target_fill

        # Tick bounds must be >= 1. 0 would make the corresponding `>=` fire on
        # the first tick, defeating the bound.
        self.ttft_max_ticks = self._clamp_ticks("ttft_max_ticks", ttft_max_ticks)
        self.partial_max_ticks = self._clamp_ticks(
            "partial_max_ticks", partial_max_ticks
        )
        self.stall_ticks = self._clamp_ticks("stall_ticks", stall_ticks)
        self.kv_high_watermark = kv_high_watermark
        self.token_usage_low_watermark = token_usage_low_watermark
        # TTFT SLA guard: if any rank's oldest schedulable waiting-prefill has
        # queued (since arrival) >= this many ms, force release regardless of the
        # fill target. None disables it. Wall-clock, but lockstep-safe: each rank
        # compares its OWN requests' ages to the threshold locally (disjoint
        # request sets across ranks), and only the OR of those per-rank booleans
        # crosses the collective — so all ranks act on the identical result the
        # same tick. (Contrast the removed per-rank hold-clock E1, which compared
        # each rank's own clock to a threshold for a GLOBAL decision → skew.)
        self.max_queue_ms = max_queue_ms
        if prefill_decode_interval < 0:
            raise ValueError(
                "prefill_decode_interval must be non-negative; "
                f"got {prefill_decode_interval}"
            )
        if admit_policy not in PREFILL_ADMIT_POLICIES:
            raise ValueError(f"unknown admit_policy={admit_policy!r}")
        self.admit_policy = admit_policy
        if admit_policy == "adaptive" and prefill_decode_interval:
            logger.info(
                "prefill_admit_policy=adaptive: ignoring "
                f"prefill_decode_interval={prefill_decode_interval}"
            )
            prefill_decode_interval = 0
        self.prefill_decode_interval = prefill_decode_interval
        # Initial ramp: while admission's own probe on every rank counts a fresh
        # request into a free seq slot and fills target_fill of a prefill chunk
        # (or the batch budget cannot take the next request; partials alone never
        # count), release at once ahead of the decode interval and adaptive rule.
        # Only those two ever hold prefill back, so only they arm it.
        self.prefill_ramp = bool(prefill_ramp) and (
            prefill_decode_interval > 0 or admit_policy == "adaptive"
        )

        # `_FIXED_SLOTS`-slot SUM-reduce buffer (gloo-safe). Encoding:
        #   slot 0 = prefillable        (SUM → n_prefillable)
        #   slot 1 = pending_tokens     (SUM → G_pending; fresh + partial remain)
        #   slot 2 = running_decode     (SUM → G_running_dec)
        #   slot 3 = kv_high flag       (SUM>0 → any prefillable rank KV-high)
        #   slot 4 = kv_low flag        (SUM>0 → any prefillable rank KV-low)
        #   slot 5 = has_partial flag   (SUM>0 → any rank mid-chunked-prefill)
        #   slot 6 = queue_hot flag     (SUM>0 → any rank's oldest waiting prefill
        #                                aged past max_queue_ms; TTFT SLA guard)
        #   slot 7 = prefill_ran flag   (SUM>0 → a rank completed a prefill
        #                                forward on the previous scheduler tick)
        #   slot 8 = arrived_requests   (SUM → G_arrived; restarts the stall
        #                                count, see _decide)
        #   slot 9 = blocked flag       (SUM → n_blocked; waiting work but the
        #                                head cannot be admitted)
        #   slot 10 = unreachable flag  (SUM → n_unreachable; no prefill and no
        #                                decode completion within the hold)
        #   slot 11 = prefill_only flag (SUM>0 → that forward decoded nothing:
        #                                the step the decode-protection
        #                                interval answers; a mixed step decoded
        #                                beside its prefill and arms none)
        #   slot 12 = prefill_budget    (SUM over prefillable ranks → what one
        #                                step can admit; the fill target's
        #                                denominator. Below max_num_batched_tokens
        #                                when mixed batching reserves decode rows)
        #   slot 13 = full-chunk flag   (SUM → n_full; written only with
        #                                prefill_ramp: `_ramp_full_chunk`)
        # With exchange_prefill_costs (DP prefill cost balancing), dp_size more:
        #   slot `_FIXED_SLOTS` + r = rank r's prefill chunk cost (one-hot, SUM
        #                → every rank's cost), read back as rank_prefill_costs
        # With cost_gate (on top of the costs), a `_Gate` after them, from
        #   `_gate_at`: waiting requests, the rank's decode step in µs and its
        #   prefill time a cost unit in ps, ranks that timed both (the divisor
        #   of the two means), request arrivals per 1000 s on ranks without
        #   prefill
        self._cost_slots = dp_size if exchange_prefill_costs else 0
        # The cost gate judges only a wait for a rank that cannot align in
        # time (n_unreachable): at 8k/1k c128 DPA its releases for stragglers
        # about to complete a decode fragmented prefills (2578 vs 2810 tok/s).
        self._cost_gate = cost_gate and exchange_prefill_costs
        # The DP group is stateless (no default process group): ask it directly.
        self._rank = (
            cpu_group.rank() if self._cost_slots and cpu_group is not None else 0
        )
        self._gate_at = _FIXED_SLOTS + self._cost_slots
        self._adapt_at = self._gate_at + (len(_Gate._fields) if self._cost_gate else 0)
        if admit_policy == "adaptive" and cpu_group is not None:
            self._rank = cpu_group.rank()
        self._reduce_buf = torch.zeros(
            self._adapt_at
            + (_ADAPT_FIXED + dp_size if admit_policy == "adaptive" else 0),
            dtype=torch.int64,
            device="cpu",
        )
        self._reduce_np = self._reduce_buf.numpy()
        # adaptive admission state (see the module-level comment)
        self._adapt_dec_fit = _EwFit(_DEC_HALF_LIFE)
        self._adapt_pf_fit = _EwFit(_PF_HALF_LIFE)
        self._adapt_last_tokens = 0
        self._adapt_prev_dec_per_rank = 0.0
        self._adapt_regret = 0.0
        self._adapt_thr_last = (0.0, 0.0, 0.0)
        self._stat_adapt_cycles = 0
        self._stat_adapt_hold_ticks = 0
        self._stat_fire_adaptive = 0
        self._stat_fire_adaptcap = 0
        self.rank_prefill_costs: list[float] = []
        # the alignment gate's waiting cost this hold episode (µs x requests)
        self._hold_cost_us = 0.0
        # Step timing for the cost gate: the interval between two decisions is
        # one scheduler step. Moving averages of a decode step and of a prefill
        # step's time per unit of the costliest chunk it ran; 0 = not yet timed.
        self._clock = clock
        self._last_call_s = None
        # this rank's request arrivals: moving average of their spacing (0 =
        # fewer than two seen) and when the last came
        self._arrival_gap_s = 0.0
        self._last_arrival_s = None
        self._prev_running_dec = 0
        self._fired_cost = 0.0
        self._decode_tick_us = 0.0
        self._prefill_ps_per_cost = 0.0

        # Episode state. All ticks decide FIRE/HOLD in lockstep, so these evolve
        # identically on every rank (deterministic).
        self._hold_ticks = 0
        self._stall_count = 0
        self._prev_pending = -1
        self._prev_prefillable = -1
        # First call fires immediately to seed the initial decode batch build-up
        # (mirrors SGL PR #19836's skip_first).
        self._first = True
        self._decode_interval_remaining = 0
        self._ramp_done = False
        self._ramp_free_slots = 0
        self._ramp_probe: Callable[[], PrefillProbe] | None = None
        self._ramp_read_kv_usage: Callable[[], float] | None = None
        self._prefill_executed_since_last_decision = False
        self._prefill_only_since_last_decision = False

        # Per-exit fire counters + hold counter for periodic logging. Each exit
        # is counted separately so the log shows WHICH reason released prefill —
        # a high fire_stall/fire_ttft vs fire_fill means the queue rarely reaches
        # target and the coalescer is mostly giving up rather than batching.
        self._stat_fire_cost = 0
        self._stat_fire_fill = 0
        self._stat_fire_stall = 0
        self._stat_fire_ttft = 0
        self._stat_fire_kv = 0
        self._stat_fire_partial = 0
        self._stat_fire_nodecode = 0
        self._stat_fire_queue_ms = 0
        self._stat_fire_vacuous = 0
        self._stat_fire_ramp = 0
        self._stat_hold = 0
        self._stat_hold_decode_interval = 0
        self._stat_log_every = int(
            os.environ.get("ATOM_PREFILL_DELAYER_LOG_EVERY", "1000")
        )

        logger.info(
            f"PrefillDelayer initialized: dp_size={dp_size} "
            f"max_num_batched_tokens={max_num_batched_tokens} "
            f"target_fill={self.target_fill} "
            f"ttft_max_ticks={self.ttft_max_ticks} "
            f"partial_max_ticks={self.partial_max_ticks} "
            f"stall_ticks={self.stall_ticks} "
            f"kv_high_watermark={kv_high_watermark} "
            f"token_usage_low_watermark={token_usage_low_watermark} "
            f"max_queue_ms={max_queue_ms} "
            f"prefill_decode_interval={prefill_decode_interval} "
            f"cost_gate={self._cost_gate} "
            f"admit_policy={admit_policy!r}"
        )

    @staticmethod
    def _clamp_ticks(name: str, value: int) -> int:
        if value < 1:
            logger.warning(
                f"{name}={value} < 1 would fire on the first tick (bound "
                "disabled); clamping to 1."
            )
            return 1
        return value

    @property
    def is_local(self) -> bool:
        return self.dp_size == 1 and self.cpu_group is None

    @property
    def ramp_active(self) -> bool:
        """The initial ramp is on: prefill is released at once, whatever the
        admit policy, while admission's probe on every rank counts a fresh
        request into a free seq slot and fills target_fill of a prefill chunk
        (or stops because the batch budget cannot take the next request)."""
        return self.prefill_ramp and not self._ramp_done

    def set_ramp_inputs(
        self,
        free_slots: int,
        probe: Callable[[], PrefillProbe],
        read_kv_usage: Callable[[], float],
    ) -> None:
        """What the next decision's initial ramp reads from the scheduler: its
        free seq slots, admission's probe of its prefill work (called only
        while the ramp is active, `_ramp_full_chunk`) and its KV reader (read
        where the scheduler passed 0.0 for its decode-protection window; the
        active ramp still ends on high KV there). The scheduler sets them every
        tick, and only when the ramp is configured (`prefill_ramp`)."""
        self._ramp_free_slots = free_slots
        self._ramp_probe = probe
        self._ramp_read_kv_usage = read_kv_usage

    def _ramp_full_chunk(
        self, prefillable: bool, running_decode_batch: int, prefill_budget: int
    ) -> bool:
        """The initial ramp's signal for this rank: admission's own probe
        counts at least one fresh request into a free seq slot, and fills
        target_fill of this step's prefill budget (after mixed decode
        reservations) or stops because what is left of it cannot take the next
        request (without chunked prefill whole prompts rarely pack to
        target_fill). Resumable partials that fill the chunk with no fresh
        request counted do not: that is one long prompt, not empty slots.
        With no free slot, an ended ramp, or a local delayer with no decode (it
        fires anyway), the probe is skipped."""
        if (
            not prefillable
            or not self.ramp_active
            or self._ramp_free_slots == 0
            or (self.is_local and not running_decode_batch)
        ):
            return False
        found = self._ramp_probe()
        return found.fresh > 0 and (
            found.budget_stopped or found.tokens >= self.target_fill * prefill_budget
        )

    def protects_decode(self, running_decode_batch: int) -> bool:
        """Whether the local decision can skip the prefillable probe during
        protection (an active initial ramp still probes its own fill)."""
        return (
            self.is_local
            and not self._first
            and running_decode_batch > 0
            and (
                self._decode_interval_remaining > 0
                or (
                    self._prefill_only_since_last_decision
                    and self.prefill_decode_interval > 0
                )
            )
        )

    def should_allow_prefill(
        self,
        prefillable: bool,
        pending_tokens: int,
        running_decode_batch: int = 0,
        kv_usage: float = 0.0,
        has_partial: bool = False,
        oldest_waiting_age_ms: float = 0.0,
        prefill_cost: float = 0.0,
        waiting_requests: int = 0,
        arrived_requests: int = 0,
        next_completion_steps: int | None = None,
        admittable_requests: int | None = None,
        *,
        prefill_budget: int,
    ) -> PrefillDecision:
        """Whether this rank may admit new prefills this tick (FIRE), and how
        many ranks have prefill to admit.

        MUST be called every tick on every DP rank (it runs a cross-DP
        all_reduce) so ranks stay in lockstep.

        Args:
            prefillable: this rank has admittable prefill work (fresh head that
                can allocate, or a resumable partial). Only prefillable ranks
                count toward the fill target and the alignment gate. During
                local decode protection, the caller uses work existence alone:
                fit cannot change the hard interval decision.
            pending_tokens: this rank's accumulated prefill tokens — fresh
                waiting new-tokens PLUS the remaining tokens of resumable
                partials — already capped at ``prefill_budget`` by the
                caller. The local scheduler bounds its scan and uses chunk
                limits, so this signal can omit work beyond that scan.
            running_decode_batch: decode seqs running on this rank (NOT counting
                mid-chunked-prefill seqs). If no rank has decode, holding wastes
                GPU → fire.
            kv_usage: fraction of KV cache blocks in use ∈ [0, 1]. Drives the
                KV-high (can't accumulate more) and KV-low (GPU starving) bounds.
            has_partial: this rank has a mid-chunked-prefill seq in flight. Its
                remaining tokens are in pending_tokens; a partial only forces
                release once held for partial_max_ticks (it holds KV), counted
                after the decode-protection interval.
            oldest_waiting_age_ms: age (ms since arrival) of this rank's oldest
                schedulable waiting prefill. If it reaches max_queue_ms, this
                rank flags the age guard; all ranks release after decode
                protection. No waiting prefill / max_queue_ms=None → inactive.
            prefill_cost: this rank's estimated prefill chunk cost (0 if none).
                With exchange_prefill_costs every rank's value is in
                ``rank_prefill_costs`` after the call.
            waiting_requests: requests on this rank a hold keeps waiting
                (fresh prefills and resumable partials); read by the cost gate.
            arrived_requests: requests added to this rank since the previous
                call; the cost gate's arrival rate.
            next_completion_steps: decode steps until one of this rank's
                running decodes reaches max_tokens if every step accepts all
                its draft tokens (EOS can come sooner); None when it runs no
                decode. Read only when this rank has no prefill and no
                waiting work.
            admittable_requests: (prefill_admit_policy adaptive) requests a
                FIRE could put into this rank's decode batch now: resumable
                partials plus waiting heads that fit the free seq slots.
                None falls back to `waiting_requests`.
            prefill_budget: the prefill tokens one step can admit on this rank
                after reserving decode work. Mixed scheduling leaves a 1/8 token
                floor when decode pages fit, or zero under page pressure.
                Required even when this rank has no prefillable work.
        """
        if (
            self.prefill_ramp
            and self.ramp_active
            and self.protects_decode(running_decode_batch)
        ):
            kv_usage = self._ramp_read_kv_usage()
        # KV + queue-age bounds are gated on this rank actually having prefill to
        # push (firing when this rank can't admit anything would be a no-op).
        low = self.token_usage_low_watermark
        kv_high = prefillable and kv_usage >= self.kv_high_watermark
        # Waiting work this rank cannot admit (no KV for its head, or the
        # head's remote KV still loading): its own decode completions or the
        # load change that, not its peers waiting, so holding cannot align it.
        blocked = not prefillable and (waiting_requests > 0 or has_partial)
        # A rank with neither aligns once a decode completes and its slot takes
        # the next request. If that cannot happen before the TTFT bound
        # releases this hold anyway, waiting for it only delays its peers.
        # hold_ticks evolves in lockstep, so every rank compares to the same
        # remaining budget.
        unreachable = (
            not prefillable
            and not blocked
            and (
                next_completion_steps is None
                or next_completion_steps > self.ttft_max_ticks - self._hold_ticks
            )
        )
        kv_low = prefillable and low is not None and kv_usage < low
        queue_hot = (
            prefillable
            and self.max_queue_ms is not None
            and oldest_waiting_age_ms >= self.max_queue_ms
        )

        self._reduce_np[0] = 1 if prefillable else 0
        # A blocked rank counts toward alignment but can admit none of its
        # pending tokens, so they must not fill the forward.
        self._reduce_np[1] = int(pending_tokens) if prefillable else 0
        self._reduce_np[2] = int(running_decode_batch)
        self._reduce_np[3] = 1 if kv_high else 0
        self._reduce_np[4] = 1 if kv_low else 0
        self._reduce_np[5] = 1 if has_partial else 0
        self._reduce_np[6] = 1 if queue_hot else 0
        self._reduce_np[7] = 1 if self._prefill_executed_since_last_decision else 0
        self._reduce_np[8] = int(arrived_requests)
        self._reduce_np[9] = 1 if blocked else 0
        self._reduce_np[10] = 1 if unreachable else 0
        self._reduce_np[11] = 1 if self._prefill_only_since_last_decision else 0
        self._reduce_np[12] = int(prefill_budget) if prefillable else 0
        if self.prefill_ramp:
            full = self._ramp_full_chunk(
                prefillable, running_decode_batch, prefill_budget
            )
            self._reduce_np[13] = 1 if full else 0
        if self._cost_slots:
            self._reduce_np[_FIXED_SLOTS : self._gate_at] = 0
            self._reduce_np[_FIXED_SLOTS + self._rank] = int(prefill_cost)
        # one scheduler step since the previous decision (0: none yet, or untimed)
        step_s = 0.0
        if self._cost_gate:
            now = self._clock()
            if self._last_call_s is not None:
                step_s = now - self._last_call_s
            self._last_call_s = now
            self._count_arrivals(now, arrived_requests)
            timed = self._decode_tick_us > 0 and self._prefill_ps_per_cost > 0
            gate = _Gate(
                waiting_requests=int(waiting_requests),
                decode_tick_us=int(self._decode_tick_us) if timed else 0,
                prefill_ps_per_cost=int(self._prefill_ps_per_cost) if timed else 0,
                timed_ranks=1 if timed else 0,
                arrivals_per_ks=(
                    0 if prefillable else int(1000 * self._arrival_rate(now))
                ),
            )
            self._reduce_np[self._gate_at : self._gate_at + len(gate)] = gate
        if self.admit_policy == "adaptive":
            if not self._cost_gate:
                now_a = self._clock()
                if self._last_call_s is not None:
                    step_s = now_a - self._last_call_s
                self._last_call_s = now_a
            w_eff = (
                waiting_requests if admittable_requests is None else admittable_requests
            )
            t0_us, a_us = self._adapt_local_fits()
            at = self._adapt_at
            buf = self._reduce_np
            buf[at] = int(w_eff) if prefillable else 0
            fitted = t0_us > 0 and a_us > 0
            buf[at + 1] = int(t0_us) if fitted else 0
            buf[at + 2] = int(a_us) if fitted else 0
            buf[at + 3] = 1 if fitted else 0
            buf[at + _ADAPT_FIXED : at + _ADAPT_FIXED + self.dp_size] = 0
            buf[at + _ADAPT_FIXED + self._rank] = int(self._adapt_last_tokens)
            self._adapt_last_tokens = 0
        if self.cpu_group is not None:
            try:
                torch.distributed.all_reduce(
                    self._reduce_buf,
                    op=torch.distributed.ReduceOp.SUM,
                    group=self.cpu_group,
                )
            except RuntimeError:
                logger.warning(
                    "PrefillDelayer all_reduce failed (peer down?); admitting "
                    "prefill and deferring to the DP-state shutdown barrier."
                )
                self._reset()
                self.rank_prefill_costs = []
                return PrefillDecision(allow=True, prefillable_ranks=0)

        # One readback for all slots (a single .tolist() beats per-slot .item()
        # boundary crossings on this per-tick hot path).
        reduced = self._reduce_buf.tolist()
        self.rank_prefill_costs = [
            float(c) for c in reduced[_FIXED_SLOTS : self._gate_at]
        ]
        return PrefillDecision(
            allow=self._decide(reduced, step_s), prefillable_ranks=int(reduced[0])
        )

    def _decide(self, reduced: list[int], step_s: float) -> bool:
        """FIRE (True) or HOLD, from the group's reduced signals."""
        (
            n_prefillable,
            g_pending,
            g_running_dec,
            kv_high_n,
            kv_low_n,
            partial_n,
            queue_hot_n,
            prefill_ran_n,
            g_arrived,
            n_blocked,
            n_unreachable,
            prefill_only_n,
            g_prefill_budget,
            n_full,
        ) = reduced[:_FIXED_SLOTS]
        if self._cost_gate:
            self._time_step(step_s, prefill_ran_n > 0)
            self._prev_running_dec = g_running_dec
        if self.admit_policy == "adaptive":
            self._adapt_observe(reduced, step_s, prefill_ran_n > 0, g_running_dec)
        # This local execution report has now participated in the global
        # decision. A later successful prefill forward sets it again.
        self._prefill_executed_since_last_decision = False
        self._prefill_only_since_last_decision = False
        any_kv_high = kv_high_n > 0
        any_kv_low = kv_low_n > 0
        any_partial = partial_n > 0
        any_queue_hot = queue_hot_n > 0

        # A prefill that actually ran on the previous tick arms the same
        # countdown on every rank. Delayer FIRE is only permission to try:
        # allocation, remote-KV handling, or queue changes may still produce a
        # decode/empty batch, which must not start a decode-protection window.
        # Nor does a mixed step: it decoded beside its prefill. The cost gate
        # above still times it as the prefill step it is.
        if prefill_only_n > 0:
            self._decode_interval_remaining = self.prefill_decode_interval

        # First call fires unconditionally (one-time warmup seed).
        if self._first:
            self._first = False
            self._reset()
            return True

        if self.prefill_ramp:
            # The initial ramp ends once a rank reports no full chunk, or KV
            # runs high; it re-arms once the group has no decode.
            if g_running_dec == 0:
                self._ramp_done = False
            elif not self._ramp_done and (n_full < self.dp_size or any_kv_high):
                self._ramp_done = True
            # Ahead of every admit policy: every rank fills a chunk into free
            # seq slots, so any wait (decode interval, rent-or-buy) would only
            # leave those slots empty. The decode interval armed by these
            # prefills applies from the first decision after the ramp.
            if not self._ramp_done and n_full == self.dp_size:
                return self._fire("ramp", g_pending)

        # Hard post-prefill decode protection. The countdown is identical on
        # all ranks because it is armed from the globally reduced execution
        # signal and schedule() calls this method in lockstep. Do not advance the
        # coalescer's own hold/TTFT episode: SGLang applies the interval before
        # invoking PrefillDelayer, so its delay budget starts afterwards.
        if self._decode_interval_remaining > 0:
            self._decode_interval_remaining -= 1
            if n_prefillable > 0 and g_running_dec > 0:
                # Not a coalescer tick, so the stall count does not advance,
                # but work that arrives in the window still restarts it.
                if self._work_changed(g_pending, n_prefillable, g_arrived):
                    self._stall_count = 0
                self._stat_hold += 1
                self._stat_hold_decode_interval += 1
                self._maybe_log()
                return False

        # Nothing to prefill anywhere → allow (vacuous), reset the episode.
        if n_prefillable == 0:
            self._reset()
            self._stat_fire_vacuous += 1
            self._maybe_log()
            return True

        # ---- must-fire bounds (release even if unaligned / underfilled) ----
        if g_running_dec == 0:
            return self._fire("nodecode", g_pending)
        if any_kv_high or any_kv_low:
            return self._fire("kv", g_pending)
        # Queue age includes backlog and prior holds. This release applies
        # after decode protection; it is not an end-to-end TTFT guarantee.
        if any_queue_hot:
            return self._fire("queue_ms", g_pending)
        if self._hold_ticks >= self.ttft_max_ticks:
            return self._fire("ttft", g_pending)
        if self.admit_policy == "adaptive":
            return self._adapt_decide(reduced, g_running_dec, g_pending)
        if any_partial and self._hold_ticks >= self.partial_max_ticks:
            return self._fire("partial", g_pending)

        # Stall: the group's work stopped changing, so more waiting will not
        # fill or align the forward. Pending tokens are capped per rank and can
        # stay flat while a decoding peer finishes a request and receives its
        # next one, so a rank turning (non-)prefillable or any arrival in the
        # group restarts the count. This also restarts it when the group
        # aligns, so ticks held unaligned never release an aligned forward.
        if self._work_changed(g_pending, n_prefillable, g_arrived):
            self._stall_count = 0
        else:
            self._stall_count += 1
        stalled = self._stall_count >= self.stall_ticks

        # ---- alignment gate: hold while a rank lacks prefill (anti-skew) for
        # stragglers to catch up, until the group's work stops changing while
        # some straggler cannot align within the TTFT bound (stall: e.g. idle
        # ranks at concurrency below dp_size) or (cost gate) the wait has cost
        # more than the unaligned prefill it avoids. A straggler that will
        # complete a decode in time is waited for even through quiet ticks: at
        # high concurrency its next request arrives with that completion. A
        # blocked rank is no straggler: waiting cannot make its head
        # admittable, so it keeps its peers company with a dummy prefill, as an
        # idle rank does once released.
        if n_prefillable + n_blocked < self.dp_size:
            if n_unreachable > 0:
                if stalled:
                    return self._fire("stall", g_pending)
                if self._cost_gate and self._alignment_wait_paid(
                    _Gate(*reduced[self._gate_at :]), g_running_dec
                ):
                    return self._fire("cost", g_pending)
            return self._hold(g_pending)

        # ---- goal: fire once the aggregate fills a worthwhile forward ----
        # What the prefillable ranks can admit this step, not the batch budget:
        # under mixed batching a rank holds decode rows back, and pending past
        # its prefill budget is work it cannot take in one step anyway.
        budget = g_prefill_budget
        fill = g_pending / budget if budget > 0 else 1.0
        if fill >= self.target_fill:
            return self._fire("fill", g_pending)

        if stalled:
            return self._fire("stall", g_pending)
        return self._hold(g_pending)

    def _work_changed(self, g_pending: int, n_prefillable: int, g_arrived: int) -> bool:
        """Whether the group's work moved since the previous coalescer tick
        (pending grew, a rank turned (non-)prefillable, or a request arrived),
        recording this tick's values for the next comparison."""
        changed = (
            g_pending > self._prev_pending
            or n_prefillable != self._prev_prefillable
            or g_arrived > 0
        )
        self._prev_pending = g_pending
        self._prev_prefillable = n_prefillable
        return changed

    def _alignment_wait_paid(self, gate: _Gate, g_running_dec: int) -> bool:
        """Whether waiting longer for alignment costs more than it can save.

        Releasing while a rank lacks prefill stalls every decode for one
        prefill step that a later aligned release would share -- if work
        reaches the ranks without prefill meanwhile. A held tick delays every
        waiting request by a decode step and saves that stall only with the
        chance of such an arrival in the tick: release once that expectation
        falls below the tick's cost, or once the wait has cost the whole stall
        (rent-or-buy). Untimed (no step measured on some rank yet): never
        paid, only the stall and must-fire bounds release."""
        timed = gate.timed_ranks
        if timed == 0:
            return False
        fire_us = (
            g_running_dec
            * max(self.rank_prefill_costs)
            * gate.prefill_ps_per_cost
            / timed
            / 1e6
        )
        if gate.arrivals_per_ks / 1e9 * fire_us < gate.waiting_requests:
            return True
        if self._hold_cost_us >= fire_us:
            return True
        self._hold_cost_us += gate.waiting_requests * gate.decode_tick_us / timed
        return False

    def _count_arrivals(self, now: float, arrived: int) -> None:
        if arrived <= 0:
            return
        if self._last_arrival_s is not None:
            gap = (now - self._last_arrival_s) / arrived
            self._arrival_gap_s = _ema(self._arrival_gap_s, gap)
        self._last_arrival_s = now

    def _arrival_rate(self, now: float) -> float:
        """Requests a second reaching this rank: the inverse of their average
        spacing, decaying while none has come for longer than that."""
        if self._arrival_gap_s <= 0:
            return 0.0
        return 1.0 / max(self._arrival_gap_s, now - self._last_arrival_s)

    def _time_step(self, step_s: float, prefill_ran: bool) -> None:
        """Fold the step run since the previous decision into the averages: a
        prefill step per unit of the costliest chunk reported when it fired, a
        decode step when decode ran and no prefill did."""
        if step_s <= 0:
            return
        if prefill_ran:
            if self._fired_cost > 0:
                self._prefill_ps_per_cost = _ema(
                    self._prefill_ps_per_cost, step_s * 1e12 / self._fired_cost
                )
            self._fired_cost = 0.0
        elif self._prev_running_dec > 0:
            self._decode_tick_us = _ema(self._decode_tick_us, step_s * 1e6)

    def _fire(self, reason: str, g_pending: int) -> bool:
        # reason ∈ {fill, stall, cost, ttft, kv, partial, nodecode, queue_ms,
        # adaptive, adaptcap, ramp};
        # each maps to a dedicated _stat_fire_<reason> slot so the log shows
        # what released.
        attr = f"_stat_fire_{reason}"
        setattr(self, attr, getattr(self, attr) + 1)
        self._fired_cost = max(self.rank_prefill_costs, default=0.0)
        if _DEBUG:
            logger.info(
                f"[PrefillDelayer] FIRE ({reason}): g_pending={g_pending} "
                f"hold_ticks={self._hold_ticks} stall={self._stall_count}"
            )
        self._reset()
        self._maybe_log()
        return True

    # ---------------- prefill_admit_policy adaptive ----------------
    def _adapt_local_fits(self) -> tuple[float, float]:
        """This rank's (T0, A) in us; 0 = not estimated yet.
        T0 = _T0_FRAC * mean decode step; A = prefill-fit intercept (prior
        share if not identifiable) clamped to [_A_MIN_FRAC, _A_MAX_FRAC] *
        mean prefill step."""
        dec = self._adapt_dec_fit
        pf = self._adapt_pf_fit
        t0 = _T0_FRAC * dec.mean_y() if dec.n >= _DEC_MIN_N else 0.0
        a = 0.0
        if pf.n >= _PF_MIN_N:
            my = pf.mean_y()
            f = pf.fit(_PF_MIN_N, _PF_MIN_CV)
            a = _PF_A_PRIOR * my if f is None or f[1] <= 0 else f[0]
            a = min(max(a, _A_MIN_FRAC * my), _A_MAX_FRAC * my)
        return t0, a

    def _adapt_max_ticks(self, t0: float, fitted: bool) -> int:
        """Cap on decisions per cycle from the TTFT budget, identical on every
        rank (t0 is the reduced mean)."""
        if not fitted or t0 <= 0:
            return max(_MIN_TICKS, _COLD_MAX_TICKS)
        mean_dec_us = t0 / _T0_FRAC
        n = round(_MAX_HOLD_MS * 1000.0 / mean_dec_us)
        return min(max(n, _MIN_TICKS), _TICKS_CAP)

    def _adapt_observe(
        self, reduced: list[int], step_s: float, prefill_ran: bool, g_running_dec: int
    ) -> None:
        """Fold the step that ran since the previous decision into the fits:
        a prefill step against the largest per-rank prefill token count, a
        decode step against the decode seqs per rank it ran with."""
        at = self._adapt_at
        if step_s > 0:
            if prefill_ran:
                toks = max(
                    reduced[at + _ADAPT_FIXED : at + _ADAPT_FIXED + self.dp_size]
                )
                if toks > 0:
                    self._adapt_pf_fit.add(float(toks), step_s * 1e6)
            elif self._adapt_prev_dec_per_rank > 0:
                self._adapt_dec_fit.add(self._adapt_prev_dec_per_rank, step_s * 1e6)
        self._adapt_prev_dec_per_rank = g_running_dec / max(self.dp_size, 1)

    def _adapt_decide(
        self, reduced: list[int], g_running_dec: int, g_pending: int
    ) -> bool:
        """Rent-or-buy: FIRE once sum_t W_t*T0 >= A*B (all reduced values)."""
        at = self._adapt_at
        w_eff, t0_sum, a_sum, fitted = reduced[at : at + _ADAPT_FIXED]
        if w_eff <= 0:
            # nothing a FIRE could admit (slots full / KV-blocked): holding is free
            return self._adapt_hold(g_pending)
        if fitted > 0:
            t0 = t0_sum / fitted
            a = a_sum / fitted
        else:
            # cold start: ratio A/T0 = 1 until the fits exist
            t0, a = 1.0, 1.0
        self._adapt_regret += w_eff * t0
        thr = a * g_running_dec
        self._adapt_thr_last = (t0, a, thr)
        # n counts decisions since the last FIRE, this one included: a FIRE
        # on the n-th follows n-1 held ticks
        n = self._hold_ticks + 1
        if n >= self._adapt_max_ticks(t0, fitted > 0):
            self._stat_adapt_cycles += 1
            return self._fire("adaptcap", g_pending)
        if n >= _MIN_TICKS and self._adapt_regret >= thr:
            self._stat_adapt_cycles += 1
            return self._fire("adaptive", g_pending)
        return self._adapt_hold(g_pending)

    def _adapt_hold(self, g_pending: int) -> bool:
        self._stat_adapt_hold_ticks += 1
        return self._hold(g_pending)

    def notify_prefill_executed(
        self, tokens: int = 0, *, decoded: bool = False
    ) -> None:
        """Report a completed local prefill forward.

        The next lockstep decision folds both flags into the existing SUM
        reduction, so every DP rank arms the interval together without adding
        a second collective to the scheduler hot path. Every prefill forward is
        timed as one (the cost gate); only one that decoded nothing arms the
        decode-protection interval.
        """
        self._prefill_executed_since_last_decision = True
        self._adapt_last_tokens += int(tokens)
        if not decoded:
            self._prefill_only_since_last_decision = True

    def notify_idle(self) -> None:
        """Report a tick the DP group spent with no work, which schedules
        nothing: the next decision follows no step, so it times none."""
        self._last_call_s = None

    def _hold(self, g_pending: int) -> bool:
        self._hold_ticks += 1
        self._stat_hold += 1
        if _DEBUG:
            logger.info(
                f"[PrefillDelayer] HOLD: g_pending={g_pending} "
                f"hold_ticks={self._hold_ticks} stall={self._stall_count} "
                f"target_fill={self.target_fill}"
            )
        self._maybe_log()
        return False

    def _reset(self) -> None:
        self._hold_ticks = 0
        self._stall_count = 0
        self._prev_pending = -1
        self._prev_prefillable = -1
        self._hold_cost_us = 0.0
        self._adapt_regret = 0.0

    def _maybe_log(self) -> None:
        # Cheap guard first — skip the counter sum entirely when logging is
        # disabled (this runs on every FIRE/HOLD tick).
        if self._stat_log_every <= 0:
            return
        total = (
            self._stat_fire_fill
            + self._stat_fire_stall
            + self._stat_fire_cost
            + self._stat_fire_ttft
            + self._stat_fire_kv
            + self._stat_fire_partial
            + self._stat_fire_nodecode
            + self._stat_fire_queue_ms
            + self._stat_fire_vacuous
            + self._stat_fire_ramp
            + self._stat_fire_adaptive
            + self._stat_fire_adaptcap
            + self._stat_hold
        )
        if total == 0:
            return
        if total % self._stat_log_every == 0:
            logger.info(
                f"[PrefillDelayer stats] total={total} "
                f"fire_fill={self._stat_fire_fill} "
                f"fire_stall={self._stat_fire_stall} "
                f"fire_cost={self._stat_fire_cost} "
                f"fire_ttft={self._stat_fire_ttft} "
                f"fire_kv={self._stat_fire_kv} "
                f"fire_partial={self._stat_fire_partial} "
                f"fire_nodecode={self._stat_fire_nodecode} "
                f"fire_queue_ms={self._stat_fire_queue_ms} "
                f"fire_vacuous={self._stat_fire_vacuous} "
                f"hold_decode_interval={self._stat_hold_decode_interval} "
                f"fire_ramp={self._stat_fire_ramp} "
                f"hold={self._stat_hold} "
                f"(hold_rate={self._stat_hold / total:.2%})"
            )
            if self.admit_policy == "adaptive":
                t0, a, thr = self._adapt_thr_last
                cyc = self._stat_adapt_cycles
                logger.info(
                    "[PrefillDelayer adaptive] "
                    f"fire_adaptive={self._stat_fire_adaptive} "
                    f"fire_cap={self._stat_fire_adaptcap} "
                    f"max_ticks={self._adapt_max_ticks(t0, t0 > 1.0)} "
                    f"T0_us={t0:.0f} A_us={a:.0f} thr={thr:.0f} "
                    f"dec_fit_n={self._adapt_dec_fit.n} pf_fit_n={self._adapt_pf_fit.n} "
                    f"hold_ticks/cycle={self._stat_adapt_hold_ticks / max(cyc, 1):.1f}"
                )
