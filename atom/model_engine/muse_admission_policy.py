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
``ADMISSION_LIMITS_BY_MAX_NUM_SEQS`` can pin explicit constants for a
serving concurrency point; any point without an entry falls back to the stock
constants.  These are hardcoded defaults: no environment variable selects
them.

``STREAM_INTERVAL`` is the chunk-coalescing threshold of Muse Spark's OpenAI
streams; the API server hands it to a stream's collector only when
``is_muse_spark`` says the served model is Muse Spark, every other model
publishes each delta at once.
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
# flushed by the collector's idle timer).
STREAM_INTERVAL = 20


def is_muse_spark(hf_config) -> bool:
    """Muse Spark by architecture or model type, on the wrapper or its text config."""
    for candidate in (hf_config, getattr(hf_config, "text_config", None)):
        if candidate is None:
            continue
        architectures = getattr(candidate, "architectures", None) or ()
        if any("musespark" in str(arch).lower() for arch in architectures):
            return True
        if (
            str(getattr(candidate, "model_type", "") or "")
            .lower()
            .startswith("muse_spark")
        ):
            return True
    return False


# Per-concurrency admission point: max_num_seqs -> (interval, min_decoding).
# 28 and 40 are listed at the stock constants so the decision is explicit;
# any point without an entry falls back to the stock constants.
ADMISSION_LIMITS_BY_MAX_NUM_SEQS = {
    28: (STOCK_INTERVAL, STOCK_MIN_DECODING),
    40: (STOCK_INTERVAL, STOCK_MIN_DECODING),
}


def admission_limits(max_num_seqs):
    """Return ``(interval, min_decoding)`` for a serving concurrency point."""
    return ADMISSION_LIMITS_BY_MAX_NUM_SEQS.get(
        int(max_num_seqs), (STOCK_INTERVAL, STOCK_MIN_DECODING)
    )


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
