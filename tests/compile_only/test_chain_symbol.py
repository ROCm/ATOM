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
from atom.model_ops.spec_sampling.verify.layout import BF16, F16, F32, TILE
from atom.model_ops.spec_sampling.verify.logits import LogitShards

#: Vocabularies the verify serves, cut into each TP's shards.
VOCABS = (129280, 151936, 163840, 200064)
NUM_VOCAB_SHARDS = (1, 2, 4, 8)
#: Slots a request past a wave's lanes, and q candidate counts off the
#: threads' multiples.
SLOTS_PER_REQ = range(2, 130)
Q_CANDIDATE_COUNTS = (100, 256, 300, 512, 768, 1000, 1024)
FORMATS = (BF16, F16, F32)
#: The floor units' finish a build compiles in, ``(filtered, has_per_req_top_k,
#: has_per_req_top_p, num_index_entry_words)``: none unfiltered, else every
#: filter and word form.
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
    geometries = {
        LogitShards(num_vocab_shards, -(-vocab_size // num_vocab_shards), TILE)
        for vocab_size in VOCABS
        for num_vocab_shards in NUM_VOCAB_SHARDS
    }
    return itertools.product(
        SLOTS_PER_REQ,
        sorted(geometries),
        Q_CANDIDATE_COUNTS,
        (False, True),
        FORMAT_FINISHES,
    )


def test_distinct_chain_builds_have_distinct_symbols():
    seen = {}
    for key in _keys():
        slots_per_req, geometry, num_q_candidates, block_verification, fmt_finish = key
        fmt, finish = fmt_finish
        symbol = chain_speculative_sampling_symbol(
            slots_per_req,
            geometry,
            num_q_candidates,
            block_verification,
            fmt,
            *finish,
        )
        assert seen.setdefault(symbol, key) == key, (symbol, seen[symbol], key)


def test_chain_symbol_spells_every_parameter():
    stem = (
        "chain_speculative_sampling_slots_per_req4_num_vocab_shards1"
        "_vocab_shard_size129280_logit_formatbf16_num_q_candidates1024"
        "_block_verification1"
    )
    stem += "_filtered1_has_per_req_top_k0_has_per_req_top_p1_index_entry_words2"
    symbol = chain_speculative_sampling_symbol(
        4, LogitShards(1, 129280, TILE), 1024, True, BF16, True, False, True, 2
    )
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"


def _cache_dir_name(symbol):
    """The compile cache's directory a launch of ``symbol`` names:
    ``launch_`` and the mangled name's identifier."""
    stem = symbol.removeprefix("_ZN4atom").removesuffix("E").lstrip("0123456789")
    return f"launch_{stem}"


def test_forced_chain_symbols_stay_one_short_digest_past_the_unforced():
    """Forced acceptance names its rates by a fixed-length digest: any slot
    count's symbol (and cache directory) stays under a file name's 255
    bytes, distinct rates name distinct builds, and no rates name the build
    as before."""
    from atom.model_ops.spec_sampling.verify.launch_keys import synthetic_rates_tag

    geometry = LogitShards(1, 163840, TILE)
    finish = (True, True, True, 2)
    seen = {}
    for num_draft_tokens in range(1, 8):
        slots_per_req = num_draft_tokens + 1
        unforced = chain_speculative_sampling_symbol(
            slots_per_req, geometry, 1024, True, BF16, *finish
        )
        for rate in (0.25, 0.5, 0.99):
            rates = (1.0, 1.0) + (rate,) * (slots_per_req - 1)
            symbol = chain_speculative_sampling_symbol(
                slots_per_req, geometry, 1024, True, BF16, *finish, rates
            )
            tag = synthetic_rates_tag(rates)
            assert len(tag) == 12
            assert symbol.removesuffix("E").endswith(f"_sr{tag}")
            assert len(_cache_dir_name(symbol)) < 255 - 16
            assert len(symbol) - len(unforced) <= len("_sr") + 12 + 1
            assert seen.setdefault(symbol, rates) == rates
        assert "_sr" not in unforced
