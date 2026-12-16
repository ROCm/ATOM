# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sampled DSpark Markov token's units on the host, apart from the kernels
so a host without the GPU compiler reaches them: a CTA's threads and keys,
a unit's histogram and the shards a rank's plane of a token splits over
(`shard_bits`)."""

THREADS = 1024
#: A head block's ids: 8 x `THREADS`, the least a unit's shard holds, so a
#: unit holds whole blocks (`q_sample_device.block_head`).
BLOCK_IDS = 8 * THREADS
#: The most ids a thread holds (consecutive), as 16-bit keys two a word.
MAX_KEYS = 128
#: A unit's histogram of a pass: its 256 bins.
UNIT_HIST_WORDS = 256
#: The most units a token of one launch has (``split``: its LDS keeps each
#: unit's histograms), a wave each of one pass (`unit_counts_out`): a wave64
#: CTA's waves, half a wave32 CTA's.
MAX_UNITS = 16


def least_shard_bits(plane_ids: int) -> int:
    """log2 of the fewest shards a token's plane of ``plane_ids`` ids splits
    over so that a CTA holds a shard's keys, `MAX_KEYS` a thread."""
    plane_shard_bits = 0
    while -(-plane_ids >> plane_shard_bits) > MAX_KEYS * THREADS:
        plane_shard_bits += 1
    return plane_shard_bits


def shard_bits(num_tokens: int, plane_ids: int, num_compute_units: int) -> int:
    """log2 num_plane_shards, the shards a one-GPU plane of a token of
    ``plane_ids`` ids splits over: at least `least_shard_bits`, then more (a
    power of two) while the tokens' units take at most a CTA of each of the
    ``num_compute_units`` CUs, no shard past the plane's `BLOCK_IDS`-id
    blocks and at most `MAX_UNITS` units a token. 0 is a CTA a token
    (``fused``), as is a split the launch cannot hold
    (`dspark_markov_sample.one_gpu_sample_args`)."""
    num_blocks = -(-plane_ids // BLOCK_IDS)
    plane_shard_bits = least_shard_bits(plane_ids)
    while (
        2 << plane_shard_bits <= num_blocks
        and 1 << (plane_shard_bits + 1) <= MAX_UNITS
        and num_tokens << (plane_shard_bits + 1) <= num_compute_units
    ):
        plane_shard_bits += 1
    return plane_shard_bits
