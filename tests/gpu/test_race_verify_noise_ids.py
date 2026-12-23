# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race verify's Philox draws keep a request's noise stream id whole:
its accept coins (`race_verify._accept_coins`) and residual race words
(`race_verify._residual_noise`), the helpers `_race_decide` and `_race_pass`
draw with, differ for ids 0 and 2^58 -- one int64 counter
``(id * 64 + slot) * vocab_size + gid`` wrapped them onto the same draws --
and for ids at and above 2^37, where that counter reached the purpose bits."""

import itertools

import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.verify.race_verify import (
    _accept_coins,
    _residual_noise,
)

DEV = "cuda"
NUM_SLOTS = 6
NUM_IDS = 512
VOCAB_SIZE = 129280
STREAMS = [0, 1, 2**37, 2**37 + 1, 2**58, 2**59 + 2**37, 2**63 - 1, -(2**63), -1]


@triton.jit
def _draw(coins_ptr, noise_ptr, streams_ptr, step, gid_base, NUM_IDS: tl.constexpr):
    request = tl.program_id(0)
    slot = tl.program_id(1)
    num_slots = tl.num_programs(1)
    stream = tl.load(streams_ptr + request)
    offs = tl.arange(0, NUM_IDS)
    noise = _residual_noise(step, stream, slot, gid_base + offs)
    row = (request * num_slots + slot) * NUM_IDS
    tl.store(noise_ptr + row + offs, noise.to(tl.int32, bitcast=True))
    if slot == 0:
        coins = _accept_coins(step, stream, offs)
        tl.store(coins_ptr + request * NUM_IDS + offs, coins)


def _draws(streams, step=7, gid_base=VOCAB_SIZE - NUM_IDS):
    ids = torch.tensor(streams, dtype=torch.int64, device=DEV)
    coins = torch.empty((len(streams), NUM_IDS), dtype=torch.float32, device=DEV)
    noise = torch.empty(
        (len(streams), NUM_SLOTS, NUM_IDS), dtype=torch.int32, device=DEV
    )
    _draw[(len(streams), NUM_SLOTS)](coins, noise, ids, step, gid_base, NUM_IDS)
    return coins.cpu(), noise.cpu()


def test_old_counter_wrapped_ids_0_and_2_58():
    """The folded counter this replaces: ids 0 and 2^58 at one (slot, gid)."""
    for slot, gid in ((0, 0), (5, VOCAB_SIZE - 1)):
        old = [((s * 64 + slot) * VOCAB_SIZE + gid) % 2**64 for s in (0, 2**58)]
        assert old[0] == old[1]


def test_distinct_ids_draw_distinct_coins_and_races():
    coins, noise = _draws(STREAMS)
    for a, b in itertools.combinations(range(len(STREAMS)), 2):
        pair = (STREAMS[a], STREAMS[b])
        # Philox words of distinct counters: an equal word 1 in 2^32 a draw
        assert (coins[a] == coins[b]).sum() <= 2, pair
        for slot in range(NUM_SLOTS):
            assert (noise[a, slot] == noise[b, slot]).sum() <= 2, (pair, slot)
    # a request's slots, and its coins and races, draw apart too
    for request in range(len(STREAMS)):
        for s, t in itertools.combinations(range(NUM_SLOTS), 2):
            assert (noise[request, s] == noise[request, t]).sum() <= 2
    assert ((coins >= 0) & (coins < 1)).all()


def test_draws_are_deterministic_and_keyed_by_step():
    coins, noise = _draws(STREAMS)
    coins2, noise2 = _draws(STREAMS)
    assert torch.equal(coins, coins2) and torch.equal(noise, noise2)
    coins3, noise3 = _draws(STREAMS, step=8)
    assert (coins != coins3).float().mean() > 0.99
    assert (noise != noise3).float().mean() > 0.99
