# SPDX-License-Identifier: MIT
"""Decode-row admission cap for a P/D consumer (``ATOM_PD_DECODE_ADMIT_CAP``).

A landed P/D receive normally starts its first decode on the next tick, so a
D rank's decode rows follow P's completion bursts. Under DP attention every
rank runs the CUDA graph of the fullest rank, and step time has a cliff
between some capture sizes (DSv4.1 DEP8 with MTP: graph 85 -> 88 costs
~2.4 ms per step for 3 more rows). The cap keeps a rank's decode rows at or
below ``cap`` by leaving landed receives parked (KV already in this rank's
pages, status ``WAITING_FOR_REMOTE_KVS``, id still in
``finished_recving_kv_req_ids``) until a row frees. The extra wait is
time-to-first-token; it never touches the inter-token latency of requests
already decoding.

``soft_wait_ms`` > 0 admits a held receive past the cap once it has waited
that long (bounded by ``max_num_seqs`` as always). Default off: the cap is 0.

``order="shortest"`` (``ATOM_PD_DECODE_ADMIT_ORDER``) lets the landed receive
with the fewest remaining ``max_tokens`` take a freed row first; ``age_ms`` > 0
puts receives held at least that long ahead of it (oldest first), so a long
request cannot starve. Ordering never admits past the cap.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

logger = logging.getLogger("atom")


class DecodeAdmitCap:
    def __init__(
        self,
        cap: int = 0,
        soft_wait_ms: float = 0.0,
        order: str = "fifo",
        age_ms: float = 0.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        log_interval_s: float = 30.0,
    ) -> None:
        if cap < 0:
            raise ValueError(f"ATOM_PD_DECODE_ADMIT_CAP must be >= 0, got {cap}")
        if soft_wait_ms < 0:
            raise ValueError(
                f"ATOM_PD_DECODE_ADMIT_SOFT_WAIT_MS must be >= 0, got {soft_wait_ms}"
            )
        if order not in ("fifo", "shortest"):
            raise ValueError(
                f"ATOM_PD_DECODE_ADMIT_ORDER must be fifo or shortest, got {order!r}"
            )
        if age_ms < 0:
            raise ValueError(f"ATOM_PD_DECODE_ADMIT_AGE_MS must be >= 0, got {age_ms}")
        self.cap = cap
        self.soft_wait_s = soft_wait_ms / 1e3
        self.order = order
        self.age_s = age_ms / 1e3
        self._clock = clock
        self._held_since: dict[str, float] = {}
        # counters for the periodic log line
        self.holds = 0  # (tick, request) hold decisions
        self.admitted_after_hold = 0
        self.soft_admits = 0
        self.max_wait_s = 0.0
        self._log_interval_s = log_interval_s
        self._last_log = clock()

    @classmethod
    def from_env(cls) -> DecodeAdmitCap:
        from atom.utils import envs

        return cls(
            envs.ATOM_PD_DECODE_ADMIT_CAP,
            envs.ATOM_PD_DECODE_ADMIT_SOFT_WAIT_MS,
            envs.ATOM_PD_DECODE_ADMIT_ORDER,
            envs.ATOM_PD_DECODE_ADMIT_AGE_MS,
        )

    @property
    def enabled(self) -> bool:
        return self.cap > 0

    @property
    def shortest_first(self) -> bool:
        return self.enabled and self.order == "shortest"

    def order_key(self, seq_id, remaining_tokens: int | None, now: float | None = None):
        """Sort key among landed receives: aged holds first (oldest first), then
        the fewest remaining tokens (unknown = last)."""
        since = self._held_since.get(str(seq_id))
        if now is None:
            now = self._clock()
        if since is not None and self.age_s > 0 and now - since >= self.age_s:
            return (0, since, 0)
        return (1, 0.0, float("inf") if remaining_tokens is None else remaining_tokens)

    def allow(self, seq_id, decode_rows: int) -> bool:
        """Whether a landed receive may start decoding now, with ``decode_rows``
        rows already running on this rank. A refusal starts (or continues) the
        request's hold."""
        if not self.enabled:
            return True
        key = str(seq_id)
        now = self._clock()
        since = self._held_since.get(key)
        if decode_rows < self.cap:
            self._forget(key, since, now)
            return True
        if (
            since is not None
            and self.soft_wait_s > 0
            and now - since >= self.soft_wait_s
        ):
            self.soft_admits += 1
            self._forget(key, since, now)
            return True
        if since is None:
            self._held_since[key] = now
        self.holds += 1
        return False

    def drop(self, seq_id) -> None:
        """Forget a request that left without being admitted (abort, failure)."""
        self._held_since.pop(str(seq_id), None)

    def prune(self, live_ids) -> None:
        live = {str(i) for i in live_ids}
        for key in [k for k in self._held_since if k not in live]:
            del self._held_since[key]

    @property
    def num_held(self) -> int:
        return len(self._held_since)

    def _forget(self, key: str, since: float | None, now: float) -> None:
        if since is not None:
            del self._held_since[key]
            self.admitted_after_hold += 1
            self.max_wait_s = max(self.max_wait_s, now - since)

    def maybe_log(self, label: str = "") -> None:
        if not self.enabled:
            return
        now = self._clock()
        if now - self._last_log < self._log_interval_s:
            return
        self._last_log = now
        logger.info(
            "%sdecode admit cap=%d: held now %d, hold decisions %d, admitted after "
            "hold %d (soft %d), max wait %.0f ms",
            label,
            self.cap,
            self.num_held,
            self.holds,
            self.admitted_after_hold,
            self.soft_admits,
            self.max_wait_s * 1e3,
        )
