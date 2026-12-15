# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sampled DSpark Markov token's units on the host, apart from the kernels
so a host without the GPU compiler reaches them: a CTA's threads and keys,
a unit's histogram and the shards a rank's plane of a token splits over
(`shard_bits`)."""

THREADS = 1024
#: The most ids a thread holds (consecutive), as 16-bit keys two a word.
MAX_KEYS = 128
#: The most head blocks a unit holds (`q_sample_device.block_head`):
#: a block is 8 keys a thread.
UNIT_BLOCKS = MAX_KEYS // 8
#: A unit's histogram: 256 bins, then (first pass only) its blocks'
#: heads from `BLOCK_HEADS_OFFSET`, 4 words each: m bits, its lowest id, Z bits, 0.
BLOCK_HEADS_OFFSET = 256
UNIT_HIST_WORDS = BLOCK_HEADS_OFFSET + 4 * UNIT_BLOCKS
#: The units one pass over a token's units takes (a load each in
#: `top_k_radix_select.unit_hists`; `unit_counts_out` a wave each,
#: `cta_waves` a pass), and so the most a token of one launch has (``split``:
#: its LDS keeps each unit's histograms); an across-ranks build takes
#: ``max_units``, a multiple of it, in passes. A wave64 CTA's waves, half a
#: wave32 CTA's.
MAX_UNITS = 16


def least_shard_bits(plane_ids: int) -> int:
    """log2 of the fewest shards a token's plane of ``plane_ids`` ids splits
    over so that a CTA holds a shard's keys, `MAX_KEYS` a thread."""
    plane_shard_bits = 0
    while -(-plane_ids >> plane_shard_bits) > MAX_KEYS * THREADS:
        plane_shard_bits += 1
    return plane_shard_bits


def shard_bits(
    num_tokens: int, plane_ids: int, tp_size: int, num_compute_units: int
) -> int:
    """log2 num_plane_shards, the shards each rank's plane of a token of
    ``plane_ids`` ids splits over: at least `least_shard_bits`, then more (a
    power of two) while the tokens' units take at most a CTA of each of the
    ``num_compute_units`` CUs, no shard past the plane's 8192-id blocks and
    at most `MAX_UNITS` units (tp_size x num_plane_shards) a token. On one
    rank, 0 is a CTA a token (``fused``), as is a split the launch cannot
    hold (`dspark_markov_sample.one_gpu_sample_args`)."""
    num_blocks = -(-plane_ids // (8 * THREADS))
    plane_shard_bits = least_shard_bits(plane_ids)
    while (
        2 << plane_shard_bits <= num_blocks
        and tp_size << (plane_shard_bits + 1) <= MAX_UNITS
        and num_tokens << (plane_shard_bits + 1) <= num_compute_units
    ):
        plane_shard_bits += 1
    return plane_shard_bits
