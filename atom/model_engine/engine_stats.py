# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Unified engine statistics.

Holds :class:`EngineStats`, which folds in the former ``SpecStats`` and
``CacheStats`` and adds a throughput section alongside them. Kept out of
``scheduler.py`` because it is engine-level rather than scheduler-level: every
scheduler owns one, and ``engine_utility`` reads the one on the scheduler it
was handed to answer ``/debug/mtp_stats``, ``/debug/cache_stats`` and
``/metrics``.

Both P/D processes replace the scheduler that ``EngineCore.__init__`` built
the handler around, so each rewires ``utility_handler.scheduler`` to the one
it actually runs; the prefill side's snapshot then carries no ``kv_blocks_*``
keys, because the decode process owns the blocks.
"""

import logging
import time
from collections import deque
from collections.abc import Callable

logger = logging.getLogger("atom")


class EngineStats:
    """Unified engine statistics: the former ``SpecStats`` and ``CacheStats``
    folded together, with a throughput section added beside them.

    Three independent sections, each gated by its own enable flag and each
    emitting at its **own pace**:

    - **spec** — speculative-decoding acceptance. Logs every
      ``spec_log_interval * mtp_k`` draft tokens (count-based).
    - **cache** — prefix-caching hit statistics. Logs every
      ``cache_log_interval`` requests (count-based).
    - **throughput** — engine-status summary line (running/waiting requests,
      KV usage, prefix-cache hit rate, prompt/generation throughput),
      mirroring vLLM's ``LoggingStatLogger``. Logs every
      ``throughput_log_interval_s`` wall-clock seconds (time-based)::

          Engine 000: Avg prompt throughput: 254.4 tokens/s, Avg generation
          throughput: 0.3 tokens/s, Running: 6 reqs, Waiting: 0 reqs, GPU KV
          cache usage: 0.0%, Prefix cache hit rate: 0.0%

      ...or every ``throughput_log_interval_steps`` forwards when that is set,
      led by the cumulative forward count -- so consecutive lines read
      ``step 40:``, ``step 80:``, not the interval repeated. The clock cannot
      align two DP ranks: they read it at the same moment but at different
      step numbers. A forward count can, see ``bump_step``.

    A disabled section's ``update_*`` / ``maybe_log_*`` entry points are
    no-ops, so callers need not guard on the feature flag.
    """

    __slots__ = (
        "_cache_interval_cached_tokens",
        "_cache_interval_compressed_tokens",
        "_cache_interval_evicted_base",
        "_cache_interval_full_tokens",
        "_cache_interval_offload_tokens",
        "_cache_interval_requests",
        "_cache_interval_reusable_tokens",
        "_cache_interval_wanted_tokens",
        "_cache_log_interval",
        "_pool_pressure",
        "_pressure_logger",
        "_recent_cached_tokens",
        "_recent_hits",
        "_recent_reusable_tokens",
        "_recent_window",
        "_spec_interval_distribution",
        "_spec_interval_draft_tokens",
        "_spec_log_interval",
        "_throughput_idle_since",
        "_throughput_last_log_time",
        "_throughput_steps",
        "_throughput_total_steps",
        "_transfer_slot_occupancy",
        "block_manager",
        "cache_enabled",
        "distribution",
        "engine_index",
        "label",
        "mtp_k",
        "num_generation_tokens",
        "num_prompt_tokens",
        "spec_enabled",
        "throughput_enabled",
        "throughput_log_interval_s",
        "throughput_log_interval_steps",
        "total_cached_tokens",
        "total_compressed_tokens",
        "total_draft_tokens",
        "total_full_tokens",
        "total_offload_tokens",
        "total_requests",
        "total_reusable_tokens",
        "total_wanted_tokens",
    )

    def __init__(
        self,
        *,
        engine_index: int = 0,
        label: str = "",
        use_spec: bool = False,
        mtp_k: int = 0,
        enable_prefix_caching: bool = False,
        enable_log_stats: bool = False,
        spec_log_interval: int = 1000,
        cache_log_interval: int = 100,
        cache_hit_rate_window: int = 1000,
        pool_pressure: Callable[[], dict[str, int]] | None = None,
        transfer_slot_occupancy: Callable[[], dict[str, int]] | None = None,
        throughput_log_interval_s: float = 10.0,
        throughput_log_interval_steps: int = 0,
    ):
        self.spec_enabled = use_spec
        self.cache_enabled = enable_prefix_caching
        self.throughput_enabled = enable_log_stats

        # ── spec section ─────────────────────────────────────────────────
        self.mtp_k = mtp_k
        # Log every spec_log_interval decode steps (in terms of draft tokens)
        self._spec_log_interval = spec_log_interval * mtp_k
        self.total_draft_tokens: int = 0
        self.distribution: dict[int, int] = {k: 0 for k in range(mtp_k + 1)}
        # Per-interval tracking
        self._spec_interval_draft_tokens: int = 0
        self._spec_interval_distribution: dict[int, int] = {
            k: 0 for k in range(mtp_k + 1)
        }

        # ── cache section ────────────────────────────────────────────────
        self._cache_log_interval = cache_log_interval
        # Read at log time rather than passed per update: the free-list scan
        # behind it is O(free blocks), which is ~10k here and would be paid
        # once per request for a line printed once per `cache_log_interval`.
        self._pool_pressure = pool_pressure
        # A P/D producer's transfer slots, when sized, get a line of their own.
        self._transfer_slot_occupancy = transfer_slot_occupancy
        self._pressure_logger = (
            self._log_pressure
            if transfer_slot_occupancy is None
            else self._log_pressure_and_transfer_slots
        )
        self.total_requests: int = 0
        self.total_cached_tokens: int = 0
        self.total_full_tokens: int = 0
        # The reuse ceiling, and the only honest denominator for a hit rate.
        #
        # `full` is not reachable: `BlockManager.can_allocate` matches over
        # `range(n_hash_blocks - 1)`, because prefill must forward at least one
        # block to produce sampler logits, so a request's own trailing block
        # never comes from cache. Dividing by `full` therefore charges both
        # pools for a block neither was ever offered, and reports a ceiling of
        # 100% that no run can reach.
        #
        # It also silently rescales with sequence length -- the unreachable
        # block is a fixed `hash_block_size`, so it is ~13% of a 1k prompt and
        # ~0.05% of a 275k one. A hit rate divided by `full` thus moves with
        # the length mix even when both pools behave identically, which is
        # exactly the confound that makes two runs incomparable.
        self.total_reusable_tokens: int = 0
        # Reuse the lmcache CPU offload tier served. Sits above the HBM walk
        # rather than inside the `cached <= ... <= reusable` chain (see
        # `update_cache`); shares only the `reusable` denominator with it.
        self.total_offload_tokens: int = 0
        # Pre-gate compressed-prefix hit tokens, and the boundary between the
        # two pools: everything below it is the paged pool's doing, everything
        # between it and `cached` is the state gates'. `reusable - compressed`
        # is reuse the paged pool could not offer; `compressed - cached` is
        # reuse it offered and the Pool.STATE gates declined.
        self.total_compressed_tokens: int = 0
        # Where the gates would have landed with every state ladder dense. It
        # sits between cached and compressed and splits the declined reuse in
        # two: below it a checkpoint was missing, above it nothing would have
        # helped. Without the split "declined" is one number and whether
        # demand-driven checkpointing applies to a workload is unfalsifiable.
        self.total_wanted_tokens: int = 0
        self._cache_interval_requests: int = 0
        self._cache_interval_cached_tokens: int = 0
        self._cache_interval_full_tokens: int = 0
        self._cache_interval_compressed_tokens: int = 0
        self._cache_interval_wanted_tokens: int = 0
        self._cache_interval_reusable_tokens: int = 0
        self._cache_interval_offload_tokens: int = 0
        # Sliding window behind `recent_cache_hit_rate`, the figure the
        # engine-status line reports. Mirrors vLLM's PrefixCachingMetrics: the
        # last N requests, aggregated incrementally so `observe` stays O(1).
        if cache_hit_rate_window <= 0:
            raise ValueError(
                f"cache_hit_rate_window must be > 0, got {cache_hit_rate_window}"
            )
        self._recent_window = cache_hit_rate_window
        self._recent_hits: deque[tuple[int, int]] = deque()
        self._recent_reusable_tokens: int = 0
        self._recent_cached_tokens: int = 0
        # Set by Scheduler for pool occupancy logging.
        self.block_manager = None
        self._cache_interval_evicted_base: int = 0

        # ── throughput section ───────────────────────────────────────────
        # A real exception, not an assert: `python -O` strips asserts, and the
        # only thing between a non-positive interval and the division in
        # `maybe_log_throughput` is this check. Stripped, the engine would die
        # of ZeroDivisionError inside the scheduler loop.
        if throughput_log_interval_s <= 0:
            raise ValueError(
                "throughput_log_interval_s must be > 0, got "
                f"{throughput_log_interval_s}"
            )
        self.engine_index = engine_index
        # Distinguishes the P/D processes, which both run as engine index 0 and
        # usually log to the same place. "" for the aggregated engine.
        self.label = label
        self.throughput_log_interval_s = throughput_log_interval_s
        # 0 keeps the clock; positive counts forwards instead.
        self.throughput_log_interval_steps = max(0, int(throughput_log_interval_steps))
        self._throughput_last_log_time = time.monotonic()
        self._throughput_steps = 0
        # Never reset: this is the number the line reports and the only one
        # two ranks can be lined up by. `_throughput_steps` is the window's.
        self._throughput_total_steps = 0
        # Start of the current idle stretch, or None while forwards are
        # running. See `note_idle`.
        self._throughput_idle_since: float | None = None
        self.num_prompt_tokens = 0
        self.num_generation_tokens = 0

    # ══ spec section ═════════════════════════════════════════════════════

    def update_spec(self, num_accepted_tokens: int) -> None:
        """Record acceptance result for one sequence in one decode step."""
        if not self.spec_enabled:
            return
        self.total_draft_tokens += self.mtp_k
        self._spec_interval_draft_tokens += self.mtp_k
        num_bonus = num_accepted_tokens - 1
        self.distribution[num_bonus] += 1
        self._spec_interval_distribution[num_bonus] += 1

        if self.total_draft_tokens % self._spec_log_interval == 0:
            self.log_spec()
            self._reset_spec_interval()

    @property
    def total_accepted(self) -> int:
        """Total number of accepted bonus tokens across all steps."""
        return sum(k * v for k, v in self.distribution.items())

    @property
    def total_steps(self) -> int:
        """Total number of decode steps recorded."""
        return sum(self.distribution.values())

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_tokens == 0:
            return 0.0
        return self.total_accepted / self.total_draft_tokens

    def spec_statistics(self) -> dict:
        """Return a summary dict compatible with engine_core reporting."""
        return {
            "total_draft_tokens": self.total_draft_tokens,
            "total_accepted_tokens": self.total_accepted,
            "acceptance_rate": self.acceptance_rate,
            "distribution": dict(self.distribution),
        }

    def reset_spec(self) -> None:
        self.total_draft_tokens = 0
        self.distribution = {k: 0 for k in range(self.mtp_k + 1)}
        self._reset_spec_interval()

    def _reset_spec_interval(self) -> None:
        self._spec_interval_draft_tokens = 0
        self._spec_interval_distribution = {k: 0 for k in range(self.mtp_k + 1)}

    def log_spec(self) -> None:
        ts = self.total_steps
        if ts == 0:
            return
        # Interval stats
        iv_steps = sum(self._spec_interval_distribution.values())
        if iv_steps == 0:
            self._reset_spec_interval()
            return
        iv_accepted = sum(k * v for k, v in self._spec_interval_distribution.items())
        iv_rate = (
            iv_accepted / self._spec_interval_draft_tokens
            if self._spec_interval_draft_tokens > 0
            else 0.0
        )
        logger.info(
            f"[MTP Stats Interval] Average toks/fwd: {1 + iv_accepted / iv_steps:.2f}, "
            f"Accepted/Total Draft tokens: {iv_accepted}/{self._spec_interval_draft_tokens}, "
            f"Acceptance rate: {iv_rate:.2%}, "
            f"Accepted tokens distribution: { {k: f'{v / iv_steps:.2%}' for k, v in self._spec_interval_distribution.items()} }"
        )
        logger.info(
            f"[MTP Stats         ] Average toks/fwd: {1 + self.total_accepted / ts:.2f}, "
            f"Accepted/Total Draft tokens: {self.total_accepted}/{self.total_draft_tokens}, "
            f"Acceptance rate: {self.acceptance_rate:.2%}, "
            f"Accepted tokens distribution: { {k: f'{v / ts:.2%}' for k, v in self.distribution.items()} }"
        )

    # ══ cache section ════════════════════════════════════════════════════

    def update_cache(
        self,
        num_cached_tokens: int,
        num_full_tokens: int,
        num_compressed_tokens: int,
        num_wanted_tokens: int,
        num_reusable_tokens: int,
        num_offload_tokens: int = 0,
    ) -> None:
        """Record cache stats for one prefill sequence.

        The first five are required because the reported rates are differences
        between them: `cached <= wanted <= compressed <= reusable <= full`. A
        defaulted argument would silently report a negative rate rather than a
        missing one.

        `reusable` is the caller's, not this class's, because the gap between
        it and `full` is a `BlockManager` matching detail (the trailing block
        has no stable hash, so it is never a reuse candidate). Recomputing it
        here would mean duplicating that rule in a second place and letting the
        two drift.

        `num_offload_tokens` is the exception, and defaults because it is not
        part of that chain: it is reuse the CPU tier served, which sits above
        the HBM walk rather than inside it. Counting it in `cached` is what
        would break the nesting -- see `_schedule_prefill_seq`.
        """
        if not self.cache_enabled:
            return
        ordered = (
            num_cached_tokens
            <= num_wanted_tokens
            <= num_compressed_tokens
            <= num_reusable_tokens
            <= num_full_tokens
        )
        if not ordered:
            # Warned and clamped, not asserted. These are logging counters, and
            # `num_cached_tokens` has four independent writers -- the CPU-offload
            # wake at `_wake_offloaded_seq` sets it without touching the two
            # hit-block counters `can_allocate` derives the rest from, so an
            # LMCache resume that loads more prefix than the GPU index held
            # produces `cached > wanted` legitimately. Aborting `schedule()`
            # over it would take the engine down to protect a log line, and
            # would do so only in builds without `-O`, so the two would differ
            # in behaviour. Clamping keeps the rates monotone and the run alive.
            logger.warning(
                "Cache stats ordering violated, clamping: cached=%d wanted=%d "
                "compressed=%d reusable=%d full=%d",
                num_cached_tokens,
                num_wanted_tokens,
                num_compressed_tokens,
                num_reusable_tokens,
                num_full_tokens,
            )
            num_full_tokens = max(num_full_tokens, 0)
            num_reusable_tokens = min(max(num_reusable_tokens, 0), num_full_tokens)
            num_compressed_tokens = min(
                max(num_compressed_tokens, 0), num_reusable_tokens
            )
            num_wanted_tokens = min(max(num_wanted_tokens, 0), num_compressed_tokens)
            num_cached_tokens = min(max(num_cached_tokens, 0), num_wanted_tokens)
        self.total_requests += 1
        self.total_cached_tokens += num_cached_tokens
        self.total_full_tokens += num_full_tokens
        self.total_reusable_tokens += num_reusable_tokens
        self.total_compressed_tokens += num_compressed_tokens
        self.total_wanted_tokens += num_wanted_tokens
        self._cache_interval_requests += 1
        self._cache_interval_cached_tokens += num_cached_tokens
        self._cache_interval_full_tokens += num_full_tokens
        self._cache_interval_reusable_tokens += num_reusable_tokens
        self._cache_interval_compressed_tokens += num_compressed_tokens
        self._cache_interval_wanted_tokens += num_wanted_tokens
        # `num_offload_tokens` is outside the `cached <= ... <= reusable` chain,
        # so the ordering clamp above never bounded it -- but the rates pair it
        # with `cached` against the same `reusable` denominator (`cache_hit_rate`
        # and `lmcache_hit_rate` are meant to partition served reuse), and the
        # documented invariant is `cached + offload <= reusable`. A CPU-tier
        # resume can report more offload reuse than the HBM walk left room for;
        # clamp so the combined rate cannot exceed 100%.
        num_offload_tokens = max(
            0, min(num_offload_tokens, num_reusable_tokens - num_cached_tokens)
        )
        self.total_offload_tokens += num_offload_tokens
        self._cache_interval_offload_tokens += num_offload_tokens

        # Slide the recent-requests window. One call is one request here, so
        # the deque length is the request count directly. Denominated in
        # `reusable`, like every rate below it — see `total_reusable_tokens`.
        self._recent_hits.append((num_reusable_tokens, num_cached_tokens))
        self._recent_reusable_tokens += num_reusable_tokens
        self._recent_cached_tokens += num_cached_tokens
        if len(self._recent_hits) > self._recent_window:
            old_reusable, old_cached = self._recent_hits.popleft()
            self._recent_reusable_tokens -= old_reusable
            self._recent_cached_tokens -= old_cached

        if self.total_requests % self._cache_log_interval == 0:
            self._log_cache()
            self._reset_cache_interval()

    @property
    def cache_hit_rate(self) -> float:
        """End-to-end reuse, against what was reusable at all.

        Lifetime figure: feeds `/debug/cache_stats`, `/metrics` and the
        cumulative row of the `[Cache Stats]` line, all cumulative by design.

        Not against `total_full_tokens`: that denominator includes each
        request's trailing block, which no cache is ever allowed to serve, so
        it reports a ceiling nothing can reach and drifts with the prompt
        length mix. `paged_hit_rate * state_hit_rate == hit_rate` exactly.
        """
        return self._rate(self.total_cached_tokens, self.total_reusable_tokens)

    @property
    def paged_hit_rate(self) -> float:
        """The paged KV pool's own hit rate, with the state cache factored out.

        Denominator is what the paged pool was asked for (`reusable`);
        numerator is what it had (`compressed`). The state gates run strictly
        after this and cannot change either term, so this number is unaffected
        by checkpoint policy -- change `--state-checkpoint-*` and this should
        not move. It answers "is the prefix still in KV?" and nothing else.

        What it charges the pool for: eviction, capacity, and genuinely novel
        prefixes. That last one is a workload property, not a defect, so this
        rate has a ceiling below 100% set by how much of the traffic is new
        text -- compare it against the dataset's theoretical prefix hit, not
        against 100%.
        """
        return self._rate(self.total_compressed_tokens, self.total_reusable_tokens)

    @property
    def state_hit_rate(self) -> float:
        """The state cache's own hit rate, with the paged pool factored out.

        Denominator is what the paged pool actually offered (`compressed`),
        NOT `reusable` -- the state gates never see a prefix the paged pool
        already lost, and charging them for it would mean a KV eviction shows
        up as a state-cache failure and sends tuning at the wrong pool. This
        is the conditional probability: given the prefix was there, did a
        checkpoint let us resume from it?

        Unlike `paged_hit_rate`, 100% is genuinely reachable here: it means
        every boundary the paged pool offered had a resumable checkpoint. The
        gap decomposes into `state_recoverable_loss_rate` (a checkpoint would
        have fixed it) and the remainder (nothing would have).
        """
        return self._rate(self.total_cached_tokens, self.total_compressed_tokens)

    @property
    def state_recoverable_loss_rate(self) -> float:
        """The part of the state cache's miss that checkpoint placement owns.

        Same denominator as `state_hit_rate`, so the two compose:
        `state_hit_rate + state_recoverable_loss_rate` is the rate the state
        cache would reach with a dense ladder. The distance from that to 1.0
        is the part no checkpoint can buy, and so the honest cap on what any
        amount of checkpoint capacity is worth.
        """
        return self._rate(
            self.total_wanted_tokens - self.total_cached_tokens,
            self.total_compressed_tokens,
        )

    @property
    def lmcache_hit_rate(self) -> float:
        """Reuse the lmcache CPU offload tier served, as a share of all reuse.

        Disjoint from the HBM walk on purpose: `total_offload_tokens` counts
        reuse claimed *above* what the walk could offer (see `update_cache`), so
        it is exactly the reuse that becomes recompute the moment the tier is
        switched off -- the whole case for the tier on a given workload, in one
        number.

        **Pairs with `cache_hit_rate`, not with `paged_hit_rate`.** Both of
        those read as "the HBM number" and only `cache_hit_rate` is a served
        quantity: `paged_hit_rate`'s numerator is `compressed`, how far the
        prefix walk reached *before* the state gates cut it. `cached + offload
        <= reusable` by construction (the clamp in `update_cache` enforces it),
        so `cache_hit_rate` and this partition the served reuse; `compressed +
        offload` does not and can
        exceed the denominator.
        """
        return self._rate(self.total_offload_tokens, self.total_reusable_tokens)

    @property
    def recent_cache_hit_rate(self) -> float | None:
        """`cache_hit_rate` over the last `cache_hit_rate_window` requests.

        What the engine-status line reports, because every other field on that
        line is windowed: a lifetime figure there stops tracking the workload,
        and on a long run it is dominated by traffic hours old. vLLM's
        `LoggingStatLogger` uses a 1000-request window for the same reason.
        Same `reusable` denominator as the lifetime rate, so the two are
        comparable.

        None when the window holds nothing, which the line renders `n/a`
        rather than as a measured 0%.
        """
        if not self._recent_reusable_tokens:
            return None
        return self._recent_cached_tokens / self._recent_reusable_tokens

    def cache_statistics(self) -> dict:
        """Counters, not rates — the caller derives those.

        Every rate this class reports is a ratio of two of these totals, and a
        rate cannot be aggregated across DP ranks that saw different token
        counts. Handing back the counts keeps the merge a sum.
        """
        return {
            "requests": self.total_requests,
            "cached_tokens": self.total_cached_tokens,
            "compressed_tokens": self.total_compressed_tokens,
            "wanted_tokens": self.total_wanted_tokens,
            # The denominator for every rate here. `full_tokens` is reported
            # too, but only so a consumer can see the unreachable gap; it is
            # not a hit-rate denominator -- see `total_reusable_tokens`.
            "reusable_tokens": self.total_reusable_tokens,
            "full_tokens": self.total_full_tokens,
            # Reuse from the CPU tier. Separate on purpose: it shares no
            # denominator with the HBM series above.
            "offload_tokens": self.total_offload_tokens,
        }

    def _reset_cache_interval(self) -> None:
        self._cache_interval_requests = 0
        self._cache_interval_cached_tokens = 0
        self._cache_interval_full_tokens = 0
        self._cache_interval_compressed_tokens = 0
        self._cache_interval_wanted_tokens = 0
        self._cache_interval_reusable_tokens = 0
        self._cache_interval_offload_tokens = 0

    @staticmethod
    def _rate(num: int, den: int) -> float:
        return num / den if den > 0 else 0.0

    def _log_cache(self) -> None:
        # compressed = pre-gate prefix hit; cached = post-gate (admitted); the
        # two differ by what the Pool.STATE gates declined, and `wanted` splits
        # that difference where it matters:
        #   Lost-to-checkpoint  wanted - cached, reuse a checkpoint at that
        #                       boundary would have delivered. What the demand
        #                       rung goes after; expected to fall toward 0 on a
        #                       workload with a genuinely shared prefix.
        #   Lost-unrecoverable  compressed - wanted, declined for a reason no
        #                       checkpoint touches: the SWA tail is gone, or the
        #                       boundary is too near the prompt's end to fork.
        # (reusable - compressed) is the rest: compressed eviction, or no reuse.
        self._cache_log_line(
            "Interval",
            self._cache_interval_requests,
            self._cache_interval_cached_tokens,
            self._cache_interval_compressed_tokens,
            self._cache_interval_wanted_tokens,
            self._cache_interval_reusable_tokens,
            self._cache_interval_full_tokens,
        )
        self._cache_log_line(
            "        ",
            self.total_requests,
            self.total_cached_tokens,
            self.total_compressed_tokens,
            self.total_wanted_tokens,
            self.total_reusable_tokens,
            self.total_full_tokens,
        )
        if self.block_manager is not None:
            occ = self.block_manager.pool_occupancy()
            evicted_iv = occ["evicted_total"] - self._cache_interval_evicted_base
            self._cache_interval_evicted_base = occ["evicted_total"]
            total = occ["total"] or 1
            logger.info(
                f"[Cache Pool          ] "
                f"used {occ['used']} ({occ['used'] / total:.0%}), "
                f"free {occ['free']} ({occ['free'] / total:.0%}), "
                f"retained-cache {occ['retained']}, "
                f"evicted this interval {evicted_iv} "
                f"(total {occ['evicted_total']})"
            )
            # Rejected chains are rehashed on the scheduler thread.
            bm = self.block_manager
            logger.info(
                f"[Prompt Chains] frontend-hashed: "
                f"adopted {bm.shipped_chains_adopted}, "
                f"rejected {bm.shipped_chains_rejected}"
            )
        self._log_pools()
        if self.total_offload_tokens:
            logger.info(
                "[Cache Stats offload] CPU-tier tokens: "
                f"interval={self._cache_interval_offload_tokens} "
                f"total={self.total_offload_tokens}"
            )
        if self._pool_pressure is not None:
            self._pressure_logger(self._pool_pressure())

    def _log_pools(self) -> None:
        """Each pool's hit rate against its own denominator.

        The `[Cache Stats]` line reports one end-to-end rate, which cannot say
        which pool to fix: the same 85% is a KV pool that lost the prefix or a
        state cache that refused to resume from it, and those want opposite
        changes. Splitting needs two denominators, because the pools are in
        series and the second only ever sees what the first passed on:

            paged = compressed / reusable      "was the prefix still in KV?"
            state = cached     / compressed    "given it was, could we resume?"
            paged * state = cached / reusable = the end-to-end rate

        So the product is exact, and the smaller factor is the bottleneck --
        that comparison is the whole point of the line. Reading `state`
        against `reusable` instead would fold KV evictions into the state
        cache's score and point tuning at the wrong pool.

        `+ckpt` is where `state` would land if every ladder were dense. It is
        the ceiling on what checkpoint placement or more slots can buy; if it
        sits near `state`, the state cache is already doing all it can and the
        remaining loss is the paged pool's.
        """
        paged = self.paged_hit_rate
        state = self.state_hit_rate
        # Which factor is further from 1.0 loses more reuse, since the rates
        # multiply. Named here rather than left to the reader because the
        # comparison is against each other, not against 100%.
        worse = "paged" if paged <= state else "state"
        logger.info(
            "[Cache Pools] "
            f"paged-hit: {paged:.2%} "
            f"({self.total_compressed_tokens}/{self.total_reusable_tokens}), "
            f"state-hit: {state:.2%} "
            f"({self.total_cached_tokens}/{self.total_compressed_tokens}), "
            f"state-hit+ckpt: {state + self.state_recoverable_loss_rate:.2%}, "
            f"combined: {self.cache_hit_rate:.2%}, "
            f"binding: {worse}"
        )
        # A second split, orthogonal to paged/state above: of all reuse, how much
        # came from HBM (paged pool) vs from the lmcache CPU offload tier. The
        # offload count sits above the HBM walk (see `update_cache`), so it is
        # exactly the reuse that reverts to recompute when the tier is switched
        # off -- i.e. the value of running lmcache on this workload, in one
        # number. Logged only when a tier is attached; the no-connector baseline
        # has total_offload_tokens==0 and its tier split is trivially HBM=all,
        # lmcache=0.
        #
        # The HBM half is `cache_hit_rate` (`cached`), NOT `paged_hit_rate`
        # (`compressed`). Both read as "the HBM number" and only one of them is
        # a *served* quantity: `compressed` is how far the prefix walk reached
        # before the state gates cut it, so it is reach, not reuse anybody got.
        # `cached + offload <= reusable` by construction (clamped in
        # `update_cache`), so these two do partition, and `combined` is exactly
        # the end-to-end rate.
        if self.total_offload_tokens:
            served = self.total_cached_tokens + self.total_offload_tokens
            logger.info(
                "[Cache Tiers] "
                f"HBM-served (KV prefix resident): {self.cache_hit_rate:.2%} "
                f"({self.total_cached_tokens}/{self.total_reusable_tokens}), "
                f"lmcache-served (CPU tier): {self.lmcache_hit_rate:.2%} "
                f"({self.total_offload_tokens}/{self.total_reusable_tokens}), "
                f"combined: {self._rate(served, self.total_reusable_tokens):.2%}"
            )

    @staticmethod
    def _log_pressure(p: dict[str, int]) -> None:
        """The two pools' own account of what they destroyed.

        `full - compressed` in the line above is reuse the paged pool did not
        have, but it cannot say why — a prompt with no shared prefix and a
        prefix evicted an hour ago read identically. These counters separate
        them, and are the only evidence that eviction happened at all:
        `blocks_evicted == 0` at the end of a run means every miss above was
        absence of reuse, not loss of it.

        Vacant is called out because it is the leading indicator. Evictions
        can only begin once it reaches 0, so a run that ends with vacant
        blocks to spare never had paged pressure whatever its hit rate.
        """
        logger.info(
            "[Pool Pressure] "
            f"paged: {p['blocks_used']}/{p['blocks_total']} used, "
            f"{p['blocks_free_reusable']} reusable-free, "
            f"{p['blocks_free'] - p['blocks_free_reusable']} vacant, "
            f"{p['blocks_indexed']} indexed | "
            f"evicted: {p['blocks_evicted']}, retired: {p['blocks_retired']} | "
            f"state: {p['slots_used']}/{p['slots_total']} used, "
            f"{p['slots_held']} checkpointed, {p['slots_vacant']} vacant"
        )
        # The state pool's own losses, which `blocks_evicted` cannot express:
        # a checkpoint can die without any block dying (`evicted`, the pool ran
        # out of slots) or *because* a block died (`orphaned`, the prefix it
        # was filed under left the KV index first). The pair says which pool to
        # grow — see `StateSlotPool.__init__` for why they are kept apart.
        logger.info(
            "[Checkpoint Fates] "
            f"kept: {p['checkpoints_kept']}, "
            f"dropped: {p['checkpoints_dropped']}, "
            f"evicted: {p['checkpoints_evicted']}, "
            f"orphaned: {p['checkpoints_orphaned']}"
        )

    def _log_pressure_and_transfer_slots(self, p: dict[str, int]) -> None:
        """`_log_pressure`, then a P/D producer's transfer slots: in use, the
        moves made, and the finished requests that found every slot taken."""
        self._log_pressure(p)
        t = self._transfer_slot_occupancy()
        logger.info(
            "[Transfer Slots] "
            f"{t['transfer_slots_used']}/{t['transfer_slots_total']} used, "
            f"{t['transfer_slot_moves']} moved, {t['transfer_slots_full']} found full"
        )

    @classmethod
    def _cache_log_line(
        cls,
        label: str,
        reqs: int,
        cached: int,
        compressed: int,
        wanted: int,
        reusable: int,
        full: int,
    ) -> None:
        """Every rate here is over `reusable`; `full` is shown, not divided by.

        `Unreachable` is the gap between them -- the trailing block of each
        request, which prefill must always compute. It is reported so the
        older `full`-denominated numbers in past logs remain translatable, and
        because a large value is itself a signal: it means short prompts
        dominate, and a run whose length mix differs this much is not
        comparable to another on hit rate alone.
        """
        logger.info(
            f"[Cache Stats {label}] Reqs: {reqs}, "
            f"Cached/Reusable: {cached}/{reusable}, "
            f"Hit: {cls._rate(cached, reusable):.2%}, "
            f"Compressed-hit: {cls._rate(compressed, reusable):.2%}, "
            f"Lost-to-checkpoint: {cls._rate(wanted - cached, reusable):.2%}, "
            f"Lost-unrecoverable: {cls._rate(compressed - wanted, reusable):.2%}, "
            f"Unreachable: {cls._rate(full - reusable, full):.2%} of {full}"
        )

    # ══ throughput section ═══════════════════════════════════════════════

    def update_throughput(
        self, num_prompt_tokens: int = 0, num_generation_tokens: int = 0
    ) -> None:
        if not self.throughput_enabled:
            return
        self.num_prompt_tokens += num_prompt_tokens
        self.num_generation_tokens += num_generation_tokens

    def bump_step(self) -> None:
        """Count one executed forward, INCLUDING an idle DP rank's dummy.

        That inclusion is the point: DP attention is lockstep, so forwards are
        the one count every rank agrees on. Skipping the dummy would drift the
        ranks apart exactly when load is unbalanced. Decode steps genuinely
        differ per rank and no counter can align them.

        Two counters, because they answer different questions: the window's
        decides when to close, the total is what the line prints. Printing the
        window's would print the interval on every line -- the same number
        forever, which lines up nothing.

        The total matches across ranks only while the DP collective is
        healthy. `_sync_dp_state` falls back to local state once the all_reduce
        raises, and from there the ranks can branch differently -- that is a
        shutdown path, but it means the number is a comparison aid, not an
        invariant to assert on.
        """
        if self.throughput_enabled:
            self._throughput_steps += 1
            self._throughput_total_steps += 1

    def note_idle(self, now: float) -> None:
        """Open an idle stretch; `note_busy` subtracts it from the window.

        Step mode only. There the window closes on a forward count, so it can
        span any amount of wall clock, while `elapsed` -- the divisor behind
        both throughputs -- is still measured on the clock. Without this the
        window's tokens are charged for time no forward ran. Time mode needs
        none of it: the interval already bounds the window.

        DP callers must pass *engine-wide* idleness. A locally idle rank still
        runs dummies for its busy peers, and that is time its tokens earned.
        """
        if (
            self.throughput_enabled
            and self.throughput_log_interval_steps
            and self._throughput_idle_since is None
        ):
            # Never behind the origin. The loop reads `now` before
            # `heartbeat_throughput`, which may have opened a window at a
            # later clock read; an anchor behind that origin would be
            # subtracted from a span the window never contained, leaving the
            # origin past `now` and the rate overstated. Mirror of the
            # re-anchor in `_open_throughput_window`, for the other direction.
            self._throughput_idle_since = max(now, self._throughput_last_log_time)

    def note_busy(self, now: float) -> None:
        """Close an idle stretch by moving the window origin past it.

        Moving the origin rather than resetting it to `now` is what keeps a
        half-filled window honest: the forwards already counted keep the time
        they actually took, and only the dead span is dropped. Resetting would
        divide their tokens by the shorter remainder and report a rate higher
        than any the engine reached.

        No mode check of its own: only `note_idle` opens a stretch, and it
        already refuses outside step mode, so there is nothing to close.
        """
        if self._throughput_idle_since is None:
            return
        self._throughput_last_log_time += now - self._throughput_idle_since
        self._throughput_idle_since = None

    def _open_throughput_window(self, now: float) -> None:
        """Start a fresh window at `now`, carrying the idle anchor with it.

        A window does close while the engine is idle -- the loop's last
        forwards fill it, and the close lands on a pass that is already idle.
        An anchor left behind the new origin would then be subtracted from a
        window that already skipped that span, putting the origin past `now`.
        """
        self._throughput_last_log_time = now
        self._throughput_steps = 0
        if self._throughput_idle_since is not None:
            self._throughput_idle_since = now

    def window_expired(self, now: float) -> bool:
        """Whether the throughput window is due to close.

        Split out so `heartbeat_throughput` can answer it without touching the
        queues or the KV pool. The busy loops call that on *every* pass, busy
        or idle, so this runs at loop frequency and says no all but once per
        interval; it takes the `now` the loop already read.

        A positive `throughput_log_interval_steps` replaces the clock with
        `bump_step`'s count.
        """
        if not self.throughput_enabled:
            return False
        if self.throughput_log_interval_steps:
            return self._throughput_steps >= self.throughput_log_interval_steps
        return now - self._throughput_last_log_time >= self.throughput_log_interval_s

    def maybe_log_throughput(
        self,
        num_running_reqs: int,
        num_waiting_reqs: int,
        kv_usage: float | None,
    ) -> None:
        if not self.throughput_enabled:
            return
        now = time.monotonic()
        elapsed = now - self._throughput_last_log_time
        # Same predicate `window_expired` answered, so a caller that skipped it
        # cannot divide by an unopened window. `elapsed` is the divisor in
        # either mode, hence the second check.
        if not self.window_expired(now) or elapsed <= 0:
            return
        if (
            not self.throughput_log_interval_steps
            and self.num_prompt_tokens == 0
            and self.num_generation_tokens == 0
            and num_running_reqs == 0
            and num_waiting_reqs == 0
        ):
            # Time mode only. There an empty window means the engine is idle
            # and the clock would emit one of these every interval forever.
            # In step mode an empty window means the opposite -- the window
            # closed, so `interval` forwards ran -- and it is a DP rank that
            # spent all of them on dummies for its peers. Suppressing it is
            # suppressing the line for exactly the rank whose absence of work
            # is what the other rank's line is being compared against.
            self._open_throughput_window(now)
            return
        prompt_throughput = self.num_prompt_tokens / elapsed
        generation_throughput = self.num_generation_tokens / elapsed
        # The prefix-cache hit rate is owned by this same object now; pull it
        # from the cache section rather than have the caller thread it in.
        # Windowed, like every other field on this line, and None — rendered
        # `n/a` — when nothing has been measured. "0.0%" is a claim about
        # reuse, and an engine that never reaches `update_cache` has made no
        # such claim: a rapidserve PREFILL engine, whose `PrefillExecutor`
        # holds no BlockManager and is handed its hit count rather than finding
        # it. Its decode peer does the lookup and does the accounting
        # (`DecodeScheduler.build_prefill_batch`), so the pair reports the rate
        # once, on the side that measured it.
        prefix_cache_hit_rate = (
            self.recent_cache_hit_rate if self.cache_enabled else None
        )
        # Leads the line: it is what two ranks are lined up by. Omitted in time
        # mode, where the count agrees across ranks about nothing.
        step_prefix = (
            f"step {self._throughput_total_steps}: "
            if self.throughput_log_interval_steps
            else ""
        )
        logger.info(
            "%sEngine %03d: %sAvg prompt throughput: %.1f tokens/s, "
            "Avg generation throughput: %.1f tokens/s, Running: %d reqs, "
            "Waiting: %d reqs, GPU KV cache usage: %s, "
            "Prefix cache hit rate: %s",
            self.label,
            self.engine_index,
            step_prefix,
            prompt_throughput,
            generation_throughput,
            num_running_reqs,
            num_waiting_reqs,
            "n/a" if kv_usage is None else f"{kv_usage * 100:.1f}%",
            (
                "n/a"
                if prefix_cache_hit_rate is None
                else f"{prefix_cache_hit_rate * 100:.1f}%"
            ),
        )
        self._open_throughput_window(now)
        self.num_prompt_tokens = 0
        self.num_generation_tokens = 0
