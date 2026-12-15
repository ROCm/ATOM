# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The chain kernel's symbol names its build: distinct builds, distinct
symbols (`launch_keys.chain_speculative_sampling_symbol`)."""

import itertools

from atom.model_ops.spec_sampling.verify.floor_bin_counts import COUNTED_KEY_BITS
from atom.model_ops.spec_sampling.verify.launch_keys import (
    chain_speculative_sampling_symbol,
)
from atom.model_ops.spec_sampling.verify.layout import BF16, F16, F32

#: Vocabularies the verify serves, cut into each TP's shards.
VOCABS = (129280, 151936, 163840)
NUM_VOCAB_SHARDS = (1, 2, 4, 8)
#: Slots a request past a wave's lanes, and q candidate counts off the
#: threads' multiples.
SLOTS_PER_REQ = range(2, 130)
Q_CANDIDATE_COUNTS = (100, 256, 300, 512, 768, 1000, 1024)
FORMATS = (BF16, F16, F32)
#: The helpers' finish a build compiles in, ``(filtered, has_per_req_top_k,
#: has_per_req_top_p, id_words)``: none unfiltered, else every filter and
#: word form.
FINISHES = ((False, False, False, 0),) + tuple(
    (True, *flags, words)
    for flags in itertools.product((False, True), repeat=2)
    for words in (1, 2)
)
#: A build's format and finish: a filtered one only over keys the floor
#: counts resolve (`renorm_build_params`).
FORMAT_FINISHES = tuple(
    (fmt, finish)
    for fmt in FORMATS
    for finish in FINISHES
    if not finish[0] or fmt.key_bits == COUNTED_KEY_BITS
)


def _keys():
    shardings = {
        (num_vocab_shards, -(-vocab_size // num_vocab_shards))
        for vocab_size in VOCABS
        for num_vocab_shards in NUM_VOCAB_SHARDS
    }
    flags = itertools.product((False, True), repeat=2)
    return itertools.product(
        SLOTS_PER_REQ, sorted(shardings), Q_CANDIDATE_COUNTS, flags, FORMAT_FINISHES
    )


def test_distinct_chain_builds_have_distinct_symbols():
    seen = {}
    for slots_per_req, sharding, num_q_candidates, flags, (fmt, finish) in _keys():
        num_vocab_shards, vocab_shard_size = sharding
        key = (
            slots_per_req,
            num_vocab_shards,
            vocab_shard_size,
            num_q_candidates,
            *flags,
            fmt,
            finish,
        )
        symbol = chain_speculative_sampling_symbol(
            slots_per_req,
            num_vocab_shards,
            vocab_shard_size,
            num_q_candidates,
            *flags,
            fmt,
            *finish,
        )
        assert seen.setdefault(symbol, key) == key, (symbol, seen[symbol], key)


def test_chain_symbol_spells_every_parameter():
    stem = (
        "chain_speculative_sampling_slots_per_req4_num_vocab_shards1"
        "_vocab_shard_size129280_logit_formatbf16_num_q_candidates1024"
        "_block_verification1_timeline0"
    )
    stem += "_filtered1_has_per_req_top_k0_has_per_req_top_p1_index_entry_words2"
    symbol = chain_speculative_sampling_symbol(
        4, 1, 129280, 1024, True, False, BF16, True, False, True, 2
    )
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
