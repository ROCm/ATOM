# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Static Race eligibility, launch geometry, mailbox sizes and draw purposes."""

from typing import NamedTuple

from atom.model_ops.spec_sampling.targets import RACE_ARCHS, RACE_REF_SHARD

#: Philox key words of the race verify's draws: (the step, the purpose), the
#: purposes beside the ratio verify's (`chain_speculative_sampling_from_renorm`
#: ``ACCEPT_TEST_PURPOSE`` 1, ``RESIDUAL_SAMPLE_PURPOSE`` 2) and the drafts'
#: noise (purpose 0), so no two consumers of a step share a key.
ACCEPT_PURPOSE = 3
RESIDUAL_PURPOSE = 4

SLOTS = 64
MAX_RANKS = 8
RACE_STRIPES = 64
RACE_WORDS = 6
# One stripe has 64 logical lanes of four ids, on both wave sizes.
STRIPE_LANES = 64
IDS_PER_LANE = 4
IDS_PER_STRIPE = STRIPE_LANES * IDS_PER_LANE
SINGLE_PASS_SHARD_SIZE = RACE_STRIPES * IDS_PER_STRIPE
MAX_SHARD_PASSES = 8
MAX_SHARD_SIZE = MAX_SHARD_PASSES * SINGLE_PASS_SHARD_SIZE
WAVES_PER_CTA = 4
MAX_CTAS = 256


def stripe_passes(logit_shard_size: int) -> int:
    """Number of 256-id segments each of the 64 stripes scans."""
    return (logit_shard_size + SINGLE_PASS_SHARD_SIZE - 1) // SINGLE_PASS_SHARD_SIZE


def scannable_shard(vocab_shard_size: int) -> bool:
    """A stripe scans complete vectors. Padding is masked at the shard end."""
    return (
        0 < vocab_shard_size <= MAX_SHARD_SIZE and vocab_shard_size % IDS_PER_LANE == 0
    )


def race_unsupported_reason(
    tp_size: int | None,
    confidence_schedule: bool,
    arch: str | None,
    num_spec_steps: int,
    vocab_size: int,
) -> str | None:
    """Static eligibility. A gathered head supplies no TP size. Binding also
    checks the stream, occupancy of compiled launches and rank agreement."""
    if tp_size is None:
        return "a draft that does not keep its LM head TP-sharded"
    if tp_size not in (1, 2, 4, MAX_RANKS):
        return f"unsupported TP size {tp_size}"
    vocab_shard_size = vocab_size // tp_size
    max_shard = MAX_SHARD_SIZE if arch == "gfx1250" else RACE_REF_SHARD
    if vocab_shard_size > max_shard:
        return (
            f"a {vocab_shard_size}-id vocab shard: it pays on shards of at most "
            f"{max_shard} ids"
        )
    if vocab_size % tp_size or not scannable_shard(vocab_shard_size):
        return f"Race needs equal shards aligned to {IDS_PER_LANE} ids"
    if confidence_schedule:
        return "the DSpark confidence scheduler"
    if num_spec_steps + 1 > SLOTS:
        return (
            f"{num_spec_steps} drafts a request: its verify takes at most "
            f"{SLOTS - 1}"
        )
    if arch not in RACE_ARCHS:
        return f"this GPU ({arch}): Race supports {', '.join(RACE_ARCHS)} only"
    return None


class Geometry(NamedTuple):
    """Whole requests per launch and the number of cooperating CTAs per slot."""

    requests_per_launch: int
    ctas_per_slot: int


def ctas_per_slot(grid: int, num_tokens: int) -> int:
    """Largest power-of-two scan group fitting every active slot in the grid."""
    assert 0 < num_tokens <= grid
    return min(
        RACE_STRIPES // WAVES_PER_CTA, 1 << ((grid // num_tokens).bit_length() - 1)
    )


def launch_grid(slots_per_req: int, ctas_per_slot: int) -> int:
    """Only whole requests launch. All of their CTAs must be resident."""
    width = slots_per_req * ctas_per_slot
    assert 0 < width <= MAX_CTAS
    return MAX_CTAS // width * width


def geometry(batch_size: int, slots_per_req: int) -> Geometry:
    assert batch_size > 0 and 2 <= slots_per_req <= SLOTS
    chunk_size = min(batch_size, MAX_CTAS // slots_per_req)
    scan_ctas = ctas_per_slot(MAX_CTAS, chunk_size * slots_per_req)
    return Geometry(MAX_CTAS // (slots_per_req * scan_ctas), scan_ctas)


def cta_counts(max_slots: int, slots_per_req: int) -> tuple[int, ...]:
    """CTA counts per slot reachable by a batch within the bound capacity.

    Larger batches reuse the grid for the largest whole chunk.
    """
    limit = min(max_slots, MAX_CTAS) // slots_per_req
    return tuple(
        sorted(
            {
                geometry(batch_size, slots_per_req).ctas_per_slot
                for batch_size in range(1, limit + 1)
            }
        )
    )


def rank_offset(tp_size, parity):
    """Byte offset of a parity's rank records after the local stripes."""
    return (RACE_STRIPES + tp_size * parity) * (MAX_CTAS * RACE_WORDS * 8)


def peer_bytes(tp_size: int) -> int:
    """Local stripes and both alternating arrays of rank records."""
    return rank_offset(tp_size, 2)
