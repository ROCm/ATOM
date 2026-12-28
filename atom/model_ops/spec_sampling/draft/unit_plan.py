# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sampled DSpark Markov token's units on the host, apart from the kernels
so a host without the GPU compiler reaches them: a CTA's threads and keys,
a unit's histogram and the shards a token's one-GPU plane splits over
(`shard_bits`)."""

THREADS = 1024
#: A head block's ids: 8 x `THREADS`, the least a unit's shard holds, so a
#: unit holds whole blocks (`q_sample_device.block_head`).
BLOCK_IDS = 8 * THREADS
#: The most ids a thread holds (consecutive), as 16-bit keys two a word.
MAX_KEYS = 128
#: The most keys a thread of a ``split`` unit holds (`shard_bits`): a split
#: unit's chain -- its two radix passes and its walk to the slots -- runs over
#: every key it holds, so it lengthens with its keys a thread, while a
#: ``fused`` token's selects over its run maxima and its candidate runs' keys
#: alone, the same whatever the batch. Past them the split unit's chain
#: outlasts the fused token's.
MAX_SPLIT_KEYS = 48
#: The most survivors of a token (`markov_survivors`) its selection holds in
#: LDS, 4 a thread (`survivor_select_and_sample`): past them its planes are
#: written whole and selected a segment at a time.
MAX_NUM_SURVIVORS = 4 * THREADS
#: The survivors of a (token, tile) its record holds, the lowest ids
#: (`markov_survivors.SURVIVOR_RECORD_WORDS`): past them they are stored in
#: place in the planes.
SURVIVORS_PER_RECORD = 2
#: A unit's histogram of a pass: its 256 bins.
UNIT_HIST_WORDS = 256
#: The most units a token of one launch has (``split``: its LDS keeps each
#: unit's histograms), a wave each of one pass (`unit_counts_out`): a wave64
#: CTA's waves, half a wave32 CTA's.
MAX_UNITS = 16


def keys_per_thread(plane_ids: int) -> int:
    """A thread's keys for ``plane_ids`` ids of a CTA: a multiple of 8 (whole
    16-byte loads)."""
    num_keys = -(-plane_ids // BLOCK_IDS) * 8
    assert num_keys <= MAX_KEYS, plane_ids
    return num_keys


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
    (``fused``): where those shards leave a unit more than `MAX_SPLIT_KEYS`
    keys a thread, and as a split the launch cannot hold
    (`markov_sample_launch.one_gpu_sample_args`)."""
    num_blocks = -(-plane_ids // BLOCK_IDS)
    plane_shard_bits = least_shard_bits(plane_ids)
    while (
        2 << plane_shard_bits <= num_blocks
        and 1 << (plane_shard_bits + 1) <= MAX_UNITS
        and num_tokens << (plane_shard_bits + 1) <= num_compute_units
    ):
        plane_shard_bits += 1
    if keys_per_thread(-(-plane_ids >> plane_shard_bits)) > MAX_SPLIT_KEYS:
        return 0
    return plane_shard_bits
