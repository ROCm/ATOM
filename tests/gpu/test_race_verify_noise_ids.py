# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race verify's Philox draws, through the helpers `_race_decide` and
`_race_pass` draw with (`race_verify._accept_coins`,
`race_verify._residual_noise`), against an independent Philox4x32-10:

- the accept coins are keyed (step, `ACCEPT_PURPOSE`) at the counter
  (0, position, id low, id high), the residual race (step,
  `RESIDUAL_PURPOSE`) at (gid, slot, id low, id high), the purpose in the key
  as `philox_uniform` keeps it, so neither shares a key with the drafts'
  noise (purpose 0) or the ratio verify's uniforms (1, 2);
- a request's noise stream id enters whole. The int64 counter these replace,
  ``((id * 64 + slot) * vocab_size + gid) | purpose << 60``, put ids 0 and
  2^58 on the same draws (the product wraps past 2^64) and let ids from 2^37
  reach the purpose bits."""

import itertools

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.verify.race_verify import (
    ACCEPT_PURPOSE,
    RESIDUAL_PURPOSE,
    _accept_coins,
    _residual_noise,
)

DEV = "cuda"
NUM_SLOTS = 6
NUM_IDS = 512
VOCAB_SIZE = 129280
STREAMS = [0, 1, 2**37, 2**37 + 1, 2**58, 2**59 + 2**37, 2**63 - 1, -(2**63), -1]
MASK = 0xFFFFFFFF


def _philox4x32(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10 (Salmon et al. 2011), numpy uint64 arrays holding
    32-bit words: its four output words."""
    u, m, s32 = np.uint64, np.uint64(MASK), np.uint64(32)
    c0, c1, c2, c3 = np.broadcast_arrays(
        *(np.asarray(c, dtype=np.int64).astype(u) & m for c in (c0, c1, c2, c3))
    )
    k0, k1 = u(k0 & MASK), u(k1 & MASK)
    for _ in range(10):
        p0 = c0 * u(0xD2511F53)
        p1 = c2 * u(0xCD9E8D57)
        c0, c1, c2, c3 = (p1 >> s32) ^ c1 ^ k0, p1 & m, (p0 >> s32) ^ c3 ^ k1, p0 & m
        k0 = (k0 + u(0x9E3779B9)) & m
        k1 = (k1 + u(0xBB67AE85)) & m
    return c0, c1, c2, c3


def _ref_word(step, purpose, c0, c1, stream):
    """The first word at key (step, purpose), counter (c0, c1, id low, id
    high), as uint32."""
    s = stream & 0xFFFFFFFFFFFFFFFF
    word = _philox4x32(c0, c1, s & MASK, s >> 32, step, purpose)[0]
    return word.astype(np.uint32)


def _uniform(words):
    """`tl.uint_to_uniform_float` of uint32 words."""
    x = words.astype(np.uint32).view(np.int32).astype(np.int64)
    x = np.where(x < 0, -x - 1, x)
    return x.astype(np.float32) * np.float32(4.6566127342e-10)


@triton.jit
def _draw(
    coins_ptr,
    noise_ptr,
    draft_ptr,
    streams_ptr,
    step,
    gid_base,
    NUM_IDS: tl.constexpr,
):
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
        if request == 0:
            # the drafts' noise as `race_sample` draws it: `tl.randint` at
            # the int64 offset (here position 0, row 0: the global id)
            draft = tl.randint(step, (gid_base + offs).to(tl.int64))
            tl.store(draft_ptr + offs, draft.to(tl.int32, bitcast=True))


def _draws(streams, step=7, gid_base=VOCAB_SIZE - NUM_IDS, with_draft=False):
    """Coins (requests, positions) fp32 and residual words (requests, slots,
    ids) uint32; ``with_draft``: also the drafts' noise words at offsets
    ``gid_base`` up (ids) uint32."""
    ids = torch.tensor(streams, dtype=torch.int64, device=DEV)
    coins = torch.empty((len(streams), NUM_IDS), dtype=torch.float32, device=DEV)
    noise = torch.empty(
        (len(streams), NUM_SLOTS, NUM_IDS), dtype=torch.int32, device=DEV
    )
    draft = torch.empty((NUM_IDS,), dtype=torch.int32, device=DEV)
    _draw[(len(streams), NUM_SLOTS)](coins, noise, draft, ids, step, gid_base, NUM_IDS)
    out = coins.cpu().numpy(), noise.cpu().numpy().view(np.uint32)
    return out + (draft.cpu().numpy().view(np.uint32),) if with_draft else out


def test_reference_philox_known_answers():
    """The reference against Random123's Philox4x32-10 known-answer vectors."""
    out = _philox4x32(0, 0, 0, 0, 0, 0)
    assert [int(w) for w in out] == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
    out = _philox4x32(
        0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0
    )
    assert [int(w) for w in out] == [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1]


def test_every_philox_consumer_of_a_step_has_its_own_key():
    """The purposes keying a step's Philox draws, one each: the drafts' noise
    (top-n and race, Triton's `tl.rand` / `tl.randint` key (step, 0)), the
    ratio verify's uniforms and the race verify's coins and races."""
    from atom.model_ops.spec_sampling.verify import (
        chain_speculative_sampling_from_renorm as chain,
    )

    purposes = [
        0,
        chain.ACCEPT_TEST_PURPOSE,
        chain.RESIDUAL_SAMPLE_PURPOSE,
        ACCEPT_PURPOSE,
        RESIDUAL_PURPOSE,
    ]
    assert len(set(purposes)) == len(purposes), purposes


@pytest.mark.parametrize("gid_base", [0, VOCAB_SIZE - NUM_IDS])
@pytest.mark.parametrize("step", [7, 2**31 - 1])
def test_draws_match_an_independent_philox(step, gid_base):
    """Every coin and residual word is the reference's at its key and
    counter, for ids 0, 2^37, 2^58, 2^63 - 1, -2^63 ...: the purpose in the
    key, the slot or position alone in the counter's second word, the id's
    two words whole."""
    coins, noise = _draws(STREAMS, step=step, gid_base=gid_base)
    offs = np.arange(NUM_IDS)
    for r, stream in enumerate(STREAMS):
        want = _ref_word(step, ACCEPT_PURPOSE, 0, offs, stream)
        np.testing.assert_array_equal(coins[r], _uniform(want), err_msg=str(stream))
        for slot in range(NUM_SLOTS):
            want = _ref_word(step, RESIDUAL_PURPOSE, gid_base + offs, slot, stream)
            np.testing.assert_array_equal(noise[r, slot], want, err_msg=str(stream))


def test_coins_races_and_draft_noise_draw_apart():
    """Where two consumers' counters coincide, their words still differ by
    the key. Stream id 0 on TP rank 0 (gid 0 up): the coin at position p and
    the residual word at slot p, gid 0 share the counter (0, p, 0, 0); the
    residual words at slot 0 share (gid, 0, 0, 0) with the drafts' noise at
    offset gid (key (step, 0), Triton's `tl.randint` as the race draft
    calls it)."""
    step = 7
    coins, noise, draft = _draws([0], step=step, gid_base=0, with_draft=True)
    coin_words = _ref_word(step, ACCEPT_PURPOSE, 0, np.arange(NUM_IDS), 0)
    np.testing.assert_array_equal(coins[0], _uniform(coin_words))
    for p in range(NUM_SLOTS):
        assert noise[0, p, 0] != coin_words[p], p
    # the drafts' key is (step, 0) at (offset low, offset high, 0, 0)
    np.testing.assert_array_equal(draft, _ref_word(step, 0, np.arange(NUM_IDS), 0, 0))
    assert (noise[0, 0] == draft).sum() <= 2
    # the ratio verify's uniforms (`philox_uniform`): key (step, 1 / 2) at
    # (position, 0, id low, id high), the coin's counter at position 0
    for purpose in (1, 2):
        assert _ref_word(step, purpose, 0, 0, 0) != coin_words[0]


def test_distinct_ids_draw_distinct_coins_and_races():
    coins, noise = _draws(STREAMS, gid_base=0)
    for a, b in itertools.combinations(range(len(STREAMS)), 2):
        pair = (STREAMS[a], STREAMS[b])
        # Philox words of distinct counters: an equal word 1 in 2^32 a draw
        assert (coins[a] == coins[b]).sum() <= 2, pair
        for slot in range(NUM_SLOTS):
            assert (noise[a, slot] == noise[b, slot]).sum() <= 2, (pair, slot)
    for request in range(len(STREAMS)):
        for s, t in itertools.combinations(range(NUM_SLOTS), 2):
            assert (noise[request, s] == noise[request, t]).sum() <= 2
    assert ((coins >= 0) & (coins < 1)).all()


def test_draws_are_deterministic_and_keyed_by_step():
    coins, noise = _draws(STREAMS)
    coins2, noise2 = _draws(STREAMS)
    assert np.array_equal(coins, coins2) and np.array_equal(noise, noise2)
    coins3, noise3 = _draws(STREAMS, step=8)
    assert (coins != coins3).mean() > 0.99
    assert (noise != noise3).mean() > 0.99
