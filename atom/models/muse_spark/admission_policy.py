# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark TP4 + EP4 admission policy, owned by ATOM.

The policy decides *when* a waiting prefill may enter a step: after an
admitted prefill it charges a debt of ``interval`` decode steps, and a new
prefill is let through once that debt is paid, the oldest waiter has been
held for ``interval`` steps, or the decode batch is starved below
``min_decoding`` (the ``max_consecutive``-bounded bypass).  It never changes
what a step computes, only the composition of the batch.

The stock constants are 96/7/1 (the released Muse Spark TP4 + EP4 configuration).
``ADMISSION_LIMIT_TIERS`` scales them by the serving concurrency point
(``max_num_seqs``), in ascending bounds:
  - ``<= 12``: interval 104, decode floor 6;
  - ``13``: 108 / 7;
  - ``14..16``: the stock 96 / 7 (for p90 interactivity);
  - ``17..30``: 76 / 10;
  - ``31..36``: 68 / 10;
  - ``37..48``: 48 / 14;
  - ``49`` and up: 36 / 16.
Higher concurrency relaxes the interval and raises the decode floor so waiting
prefills are not starved.  These are hardcoded defaults: no environment
variable selects them.

``STREAM_INTERVAL`` is the chunk-coalescing threshold of Muse Spark's OpenAI
streams; the API server hands it to a stream's collector only when
``atom.config.is_muse_spark_hf`` says the served model is Muse Spark, every
other model publishes each delta at once.
"""

from dataclasses import dataclass, field

# Default Muse Spark TP4 + EP4 admission constants.
STOCK_INTERVAL = 96
STOCK_MIN_DECODING = 7
MAX_CONSECUTIVE = 1
# A waiting request is protected from `take_shortest` for this many admissions
# once it has been passed over (see `note_fresh_admission`).
MAX_BYPASSES = 8
# A started prefill with at most this many prompt tokens left resumes without
# waiting out the interval: the piece left after a state checkpoint cut the
# prefill (a few dozen to a few hundred tokens) costs one short forward, and
# the interval would add ~`interval` decode steps (seconds) to the request's
# first token.
TINY_RESUME_TOKENS = 512

# Muse Spark's OpenAI streams: once an unpublished chunk has buffered this
# many token ids it is flushed to the client (the first token, a chunk without
# tokens and the last chunk are sent at once; a stream that goes quiet is
# flushed by the collector's idle timer).  Raised from 20 to 60 to coalesce
# the detokenizer/serializer work on the scheduler thread without changing the
# served token stream or the SA `full_response_itl` measurement.
STREAM_INTERVAL = 60


# Per-concurrency admission tiers: (max_num_seqs upper bound, (interval,
# min_decoding)), in ascending order; None is the open-ended last tier.
# ``<= 12`` runs a longer 104-step decode interval with a lower 6 decode
# floor; 13 runs 108/7; 14..16 keeps the tight 96/7/1 point for p90
# interactivity; 17..30, 31..36 and 37..48 relax the interval and raise the
# decode floor so waiting prefills are not starved; 49 and up runs the high
# concurrency point.
ADMISSION_LIMIT_TIERS = (
    (12, (104, 6)),
    (13, (108, 7)),
    (16, (96, 7)),
    (30, (76, 10)),
    (36, (68, 10)),
    (48, (48, 14)),
    (None, (36, 16)),
)


def admission_limits(max_num_seqs):
    """Return ``(interval, min_decoding)`` for a serving concurrency point
    (``max_num_seqs``)."""
    point = int(max_num_seqs)
    for upper, limits in ADMISSION_LIMIT_TIERS:
        if upper is None or point <= upper:
            return limits
    raise AssertionError("ADMISSION_LIMIT_TIERS must end with an open tier")


@dataclass
class MuseAdmissionPolicy:
    """Prefill admission state machine with per-concurrency constants."""

    interval: int = STOCK_INTERVAL
    min_decoding: int = STOCK_MIN_DECODING
    max_consecutive: int = MAX_CONSECUTIVE
    debt: int = 0
    consecutive: int = 0
    force_interval: bool = False
    held: dict = field(default_factory=dict)
    bypassed: dict = field(default_factory=dict)
    oldest: object = None

    @classmethod
    def for_max_num_seqs(cls, max_num_seqs):
        interval, min_decoding = admission_limits(max_num_seqs)
        return cls(interval=interval, min_decoding=min_decoding)

    @property
    def limits(self):
        return (self.interval, self.min_decoding, self.max_consecutive)

    def allow(self, available, waiting_ids):
        pending = set(waiting_ids)
        self.held = {k: n for k, n in self.held.items() if k in pending}
        self.bypassed = {k: n for k, n in self.bypassed.items() if k in pending}
        if not available or not self.debt:
            return True
        if available < self.min_decoding:
            return self.consecutive < self.max_consecutive
        if self.force_interval:
            return False
        return max(self.held.values(), default=0) >= self.interval

    def note_prefill(self, admitted, available):
        overdue = max(self.held.values(), default=0) >= self.interval
        self.debt = self.interval
        self.consecutive = self.consecutive + 1 if available else 0
        self.force_interval = overdue and self.consecutive >= self.max_consecutive
        for key in admitted:
            self.held.pop(key, None)

    def note_decode(self, waiting_ids, blocked):
        self.debt = max(0, self.debt - 1)
        self.consecutive = 0
        if not self.debt:
            self.force_interval = False
        if blocked:
            for key in waiting_ids:
                self.held[key] = min(self.interval, self.held.get(key, 0) + 1)

    def take_shortest(self, scheduler):
        waiting = scheduler.waiting
        self.oldest = None
        # Keep bookkeeping and resumed tier loads in their normal priority slots.
        if len(waiting) == 1 or not scheduler._is_admittable_prefill(waiting[0]):
            return waiting.popleft()
        ranked = []
        for index, seq in enumerate(waiting):
            if not scheduler._is_admittable_prefill(seq):
                continue
            if scheduler._tier_waiter_resume(seq) is not None:
                key = (0, 0)
            else:
                hbm = scheduler.block_manager.can_allocate_memoized(seq)
                if hbm < 0:
                    continue
                if self.oldest is None:
                    self.oldest = seq.id
                protected = self.bypassed.get(seq.id, 0) >= MAX_BYPASSES
                connector = scheduler.kv_connector
                peek = getattr(connector, "peek_prefix_for_order", None)
                tier = peek(seq) if peek is not None else 0
                hit = max(hbm * scheduler.block_manager.hash_block_size, tier)
                key = (1, 0) if protected else (2, max(0, seq.num_tokens - hit))
            ranked.append((key, index))
        if not ranked:
            return waiting.popleft()
        _, index = min(ranked)
        chosen = waiting[index]
        del waiting[index]
        return chosen

    def note_fresh_admission(self, seq_id):
        if self.oldest is not None and self.oldest != seq_id:
            self.bypassed[self.oldest] = min(
                MAX_BYPASSES, self.bypassed.get(self.oldest, 0) + 1
            )
        self.bypassed.pop(seq_id, None)
        self.oldest = None
