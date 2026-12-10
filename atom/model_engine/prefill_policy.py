# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in prefill holds for decode-heavy serving: the duty cycle
(``ATOM_SCHED_PREFILL_DUTY``), the finish hold (``ATOM_SCHED_FINISH_HOLD_LEFT``)
and the ITL-risk hold (``ATOM_SCHED_ITL_RISK_MS``). All are off by default.

Without ``enable_mixed_prefill_decode`` prefill and decode never share a step,
so a running decode makes no progress during a prefill step. Each hold skips
prefill on ticks where that stall would hurt a running decode, and each hold
is bounded by :class:`BoundedHold`: it lasts at most ``max_hold_s``, then one
tick is released, so prefill cannot starve. Holding changes only which steps
run, never their numerics. The scheduler turns all three off under mixed
prefill+decode steps, where the premise does not hold.

The finish and ITL-risk holds read a request's ``max_tokens`` as its output
length and do not read ``ignore_eos``, so they fit fixed-length traffic: a
request that may stop on EOS is held for as if it ran to ``max_tokens``.
Output tokens exclude the deferred / speculative placeholders
(:func:`done_tokens`).
"""

from __future__ import annotations

import math

# exponential averaging weight per decode-tick sample (ItlRiskHold)
_EMA = 0.1


def done_tokens(seq) -> int:
    """Output tokens a request really has: the deferred / speculative
    placeholders at the end of `token_ids` are not output yet."""
    return seq.num_completion_tokens - seq.num_placeholder_tokens


class BoundedHold:
    """A prefill hold that lasts at most ``max_hold_s`` (0: never holds); then
    one tick is released and a new hold may start."""

    def __init__(self, max_hold_s: float):
        self.max_hold_s = max_hold_s
        self._since: float | None = None

    def hold(self, now: float, due: bool) -> bool:
        """Whether this tick should skip prefill. ``due``: the policy wants a
        hold; False resets the hold clock."""
        if not due or self.max_hold_s <= 0:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        elif now - self._since >= self.max_hold_s:
            self._since = None
            return False
        return True


class PrefillDuty(BoundedHold):
    """Keeps the share of recent step time spent in prefill at or below
    ``target`` while any decode is running. Admitting prefill whenever there
    is some lets a burst of long prefills stall every decode back to back, and
    the requests that overlap the burst carry it in their inter-token latency.
    Past ``target`` the tick schedules decode only, until the share falls back
    or the hold is released.

    Step time is the wall time between two ``schedule()`` calls. Under
    deferred output the forward RPC of step n returns once step n-1 has
    finished on the device, so that interval is charged to the step scheduled
    two calls earlier. Shares decay with time constant ``tau_s``, idle time
    included; an idle gap (no request in flight) is charged to no step
    (:meth:`idle`).
    """

    def __init__(
        self, target: float, tau_s: float, max_hold_s: float, max_wait_s: float = 0.0
    ):
        super().__init__(max_hold_s)
        self.target = target
        self.tau_s = tau_s
        # Never hold while the oldest prefill has waited this long (0: off), so a
        # load above `target` raises TTFT by a bounded amount instead of piling up.
        self.max_wait_s = max_wait_s
        self.prefill_s = 0.0
        self.decode_s = 0.0
        self._last_t: float | None = None
        # kinds of the steps scheduled by the previous two calls, oldest first
        self._kinds: list[str | None] = [None, None]

    def observe(self, now: float, kind: str | None) -> None:
        """After a schedule() call that produced a step of ``kind``
        ('p' prefill, 'd' decode, None nothing). History decays over every
        interval; only an interval that ran a step is charged to it."""
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                self._decay(dt)
                charged = self._kinds[0]
                if charged == "p":
                    self.prefill_s += dt
                elif charged == "d":
                    self.decode_s += dt
        self._kinds = [self._kinds[1], kind]
        self._last_t = now

    def idle(self, now: float) -> None:
        """The engine had no request in flight since the last observation
        (`EngineCore.busy_loop` does not call schedule() then): that gap ran
        no step, so it only decays the history, and no step is pending."""
        if self._last_t is not None and now > self._last_t:
            self._decay(now - self._last_t)
        self._kinds = [None, None]
        self._last_t = now

    def _decay(self, dt: float) -> None:
        decay = math.exp(-dt / self.tau_s)
        self.prefill_s *= decay
        self.decode_s *= decay

    def share(self) -> float:
        total = self.prefill_s + self.decode_s
        return self.prefill_s / total if total > 0 else 0.0

    def hold(self, now: float, decoding: bool, oldest_wait_s=None) -> bool:
        """Whether this tick should skip prefill. ``oldest_wait_s``: a callable
        giving how long the oldest pending prefill has waited, asked only when
        a hold is otherwise due."""
        due = (
            decoding
            and self.share() > self.target
            and not (
                self.max_wait_s > 0
                and oldest_wait_s is not None
                and oldest_wait_s() >= self.max_wait_s
            )
        )
        return super().hold(now, due)


class FinishHold(BoundedHold):
    """Holds prefill while a short running request is about to finish.

    The scored metric (per-request inter-token latency,
    ``(latency - TTFT) / (output_len - 1)``) charges a prefill stall per output
    token, so it hurts a short request far more than a long one. When a short
    running request is a few steps from its ``max_tokens``, holding the
    prefill for those steps lets it finish unstalled, and the prefill then
    stalls one request fewer.

    Due while some running decode with ``max_tokens <= max_tokens_cap`` has at
    most ``tokens_left`` tokens to go to its ``max_tokens``. In tokens, not
    steps: tokens per step depend on acceptance. EOS can end a request sooner;
    ``max_tokens`` is only an upper bound, so the policy never holds for a
    request that cannot end.
    """

    def __init__(self, tokens_left: int, max_hold_s: float, max_tokens_cap: int):
        super().__init__(max_hold_s)
        self.tokens_left = tokens_left
        self.max_tokens_cap = max_tokens_cap

    def due(self, running) -> bool:
        """Whether some running decode is a short request near its end."""
        reach = self.tokens_left
        for seq in running:
            if seq.is_partial_prefill:
                continue
            if seq.max_tokens > self.max_tokens_cap:
                continue
            if seq.max_tokens - done_tokens(seq) <= reach:
                return True
        return False


class ItlRiskHold(BoundedHold):
    """Holds a prefill while its stall would push some running decode from at
    or below the target ITL ``theta`` to above it.

    The scored interactivity is a percentile over requests of
    ``(latency - TTFT) / (output_len - 1)``: a stall of S seconds adds
    ``S / (output_len - 1)`` to one request's value. Only requests near the
    percentile matter: one that ends far below ``theta`` absorbs the stall,
    and one that is above it anyway is lost either way. So hold while some
    running decode is at risk, and release otherwise -- instead of holding
    every prefill for a fixed number of steps or a duty cycle.

    Per running decode (its own ``max_tokens`` is its output length):
        base = (elapsed since its first token + steps_left * decode_step) / (max_tokens - 1)
        at risk  <=>  base <= theta < base + stall / (max_tokens - 1)
    ``decode_step`` and the tokens a decode gains per step are measured here
    (exponential averages over consecutive decode ticks); the stall is
    ``pf_fixed + pf_per_ktok * tokens`` for the prefill tokens pending this
    tick. Both stall constants are the deployment's own prefill timing (model
    and GPU): the scheduler requires them to be set.
    """

    def __init__(
        self,
        theta_ms: float,
        max_hold_s: float,
        pf_fixed_ms: float,
        pf_ms_per_ktok: float,
    ):
        super().__init__(max_hold_s)
        self.theta_s = theta_ms / 1000.0
        self.pf_fixed_s = pf_fixed_ms / 1000.0
        self.pf_s_per_tok = pf_ms_per_ktok / 1e6
        self.decode_step_s: float | None = None
        self.tokens_per_step: float | None = None
        self._kinds: list[str | None] = [None, None]
        self._last_t: float | None = None
        self._last_tokens: dict[int, int] = {}

    def observe(self, now: float, kind: str | None, running) -> None:
        """After a schedule() call that produced a step of ``kind`` ('p', 'd' or
        None). Learns the decode step time and the tokens a decode gains per
        step from runs of consecutive decode ticks (prefill ticks and their
        deferred outputs are skipped)."""
        clean = kind == "d" and self._kinds[0] == "d" and self._kinds[1] == "d"
        if clean and self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                self.decode_step_s = (
                    dt
                    if self.decode_step_s is None
                    else self.decode_step_s + _EMA * (dt - self.decode_step_s)
                )
        tokens = {}
        if kind == "d":
            for seq in running:
                if not seq.is_partial_prefill:
                    tokens[seq.id] = done_tokens(seq)
            if clean and self._last_tokens:
                gains = [
                    n - self._last_tokens[i]
                    for i, n in tokens.items()
                    if i in self._last_tokens
                ]
                if gains:
                    g = sum(gains) / len(gains)
                    if g > 0:
                        self.tokens_per_step = (
                            g
                            if self.tokens_per_step is None
                            else self.tokens_per_step
                            + _EMA * (g - self.tokens_per_step)
                        )
        self._last_tokens = tokens
        self._kinds = [self._kinds[1], kind]
        self._last_t = now

    def idle(self) -> None:
        """No request was in flight since the last observation: the next
        intervals are not consecutive decode steps of the last ones. The
        learned rates stay."""
        self._kinds = [None, None]
        self._last_tokens = {}
        self._last_t = None

    def stall_s(self, prefill_tokens: int) -> float:
        return self.pf_fixed_s + self.pf_s_per_tok * prefill_tokens

    def due(self, wall_now: float, running, prefill_tokens: int) -> bool:
        """Whether this tick's prefill (``prefill_tokens`` pending) would push
        some running decode across ``theta``. False until both rates are
        measured."""
        step = self.decode_step_s
        per_step = self.tokens_per_step
        if step is None or not per_step:
            return False
        stall = self.stall_s(prefill_tokens)
        theta = self.theta_s
        for seq in running:
            if seq.is_partial_prefill or seq.first_token_time <= 0.0:
                continue
            out_len = seq.max_tokens
            if out_len is None or out_len < 2:
                continue
            left = max(0, out_len - done_tokens(seq))
            base = (
                max(0.0, wall_now - seq.first_token_time)
                + math.ceil(left / per_step) * step
            ) / (out_len - 1)
            if base <= theta < base + stall / (out_len - 1):
                return True
        return False
