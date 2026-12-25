# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Check both the FlyDSL Race stages and the Triton reference against
an independent Philox4x32-10 (`philox_reference`).

- the accept coins are keyed (step, `ACCEPT_PURPOSE`) at the counter
  (0, position, id low, id high), the residual race (step,
  `RESIDUAL_PURPOSE`) at (gid, slot, id low, id high), the purpose in the key
  as `philox_uniform` keeps it, so neither shares a key with the drafts'
  noise (purpose 0) or the ratio verify's uniforms (1, 2;
  `tests/compile_only/test_lossless_philox_purposes.py`);
- a request's noise stream id enters whole. The int64 counter these replace,
  ``((id * 64 + slot) * vocab_size + gid) | purpose << 60``, put ids 0 and
  2^58 on the same draws (the product wraps past 2^64) and let ids from 2^37
  reach the purpose bits."""

import itertools

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int32, Int64
from philox_reference import philox_word, uint_to_uniform_float

from atom.model_ops.spec_sampling.verify import race_stages as race
from atom.mono.device.ops import kernel_symbol, rsrc
from gpu.race_oracle import (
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


_STREAM = fx.Stream(None)


@flyc.kernel(
    name=kernel_symbol("test_dense_race_noise"), known_block_size=[NUM_IDS, 1, 1]
)
def _words(out: Int64, ids: Int64, step: Int32, base: Int32):
    request = fx.block_idx.x
    slot = fx.block_idx.y
    gid = fx.thread_idx.x
    a = {"noise_stream_ids": ids, "step": step}
    stream = race._stream(a, request)
    word = race._word(a, stream, race.RESIDUAL_PURPOSE, slot, base + gid)
    row = request * (NUM_SLOTS + 1)
    bo.buffer_store(word, rsrc(out), (row + slot) * NUM_IDS + gid)
    if slot == 0:
        coin = race._word(a, stream, race.ACCEPT_PURPOSE, gid, Int32(0))
        bo.buffer_store(coin, rsrc(out), (row + NUM_SLOTS) * NUM_IDS + gid)


@flyc.jit
def _run_words(
    out: Int64, ids: Int64, step: Int32, base: Int32, stream: fx.Stream = _STREAM
):
    _words(out, ids, step, base).launch(
        grid=(len(STREAMS), NUM_SLOTS, 1), block=(NUM_IDS,), stream=stream
    )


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
            # the drafts' noise word: Triton's Philox at the drafts' key
            # (step, 0) and counter (the int64 offset's words, 0, 0), as
            # `race_sample._race_noise` keys it (here position 0, row 0: the
            # global id)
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


@pytest.mark.parametrize("gid_base", [0, VOCAB_SIZE - NUM_IDS])
@pytest.mark.parametrize("step", [7, 2**31 - 1])
def test_draws_match_an_independent_philox(step, gid_base):
    """Every coin and residual word is the reference's at its key and
    counter, for ids 0, 2^37, 2^58, 2^63 - 1, -2^63 ...: the purpose in the
    key, the slot or position alone in the counter's second word, the id's
    two words whole."""
    coins, noise = _draws(STREAMS, step=step, gid_base=gid_base)
    ids = torch.tensor(STREAMS, device=DEV, dtype=torch.int64)
    raw = torch.empty(
        (len(STREAMS), NUM_SLOTS + 1, NUM_IDS), device=DEV, dtype=torch.int32
    )
    _run_words(
        raw.data_ptr(),
        ids.data_ptr(),
        step,
        gid_base,
        stream=torch.cuda.current_stream(),
    )
    words = raw.cpu().numpy().view(np.uint32)
    np.testing.assert_array_equal(words[:, :NUM_SLOTS], noise)
    offs = np.arange(NUM_IDS)
    for r, stream in enumerate(STREAMS):
        want = philox_word(step, ACCEPT_PURPOSE, 0, offs, stream)
        np.testing.assert_array_equal(words[r, NUM_SLOTS], want)
        np.testing.assert_array_equal(
            coins[r], uint_to_uniform_float(want), err_msg=str(stream)
        )
        for slot in range(NUM_SLOTS):
            want = philox_word(step, RESIDUAL_PURPOSE, gid_base + offs, slot, stream)
            np.testing.assert_array_equal(noise[r, slot], want, err_msg=str(stream))


def test_coins_races_and_draft_noise_draw_apart():
    """Where two consumers' counters coincide, their words still differ by
    the key. Stream id 0 on TP rank 0 (gid 0 up): the coin at position p and
    the residual word at slot p, gid 0 share the counter (0, p, 0, 0); the
    residual words at slot 0 share (gid, 0, 0, 0) with the drafts' noise at
    offset gid (key (step, 0), the Philox word `race_sample._race_noise`
    draws)."""
    step = 7
    coins, noise, draft = _draws([0], step=step, gid_base=0, with_draft=True)
    coin_words = philox_word(step, ACCEPT_PURPOSE, 0, np.arange(NUM_IDS), 0)
    np.testing.assert_array_equal(coins[0], uint_to_uniform_float(coin_words))
    for p in range(NUM_SLOTS):
        assert noise[0, p, 0] != coin_words[p], p
    # the drafts' key is (step, 0) at (offset low, offset high, 0, 0)
    draft_words = philox_word(step, 0, np.arange(NUM_IDS), 0, 0)
    np.testing.assert_array_equal(draft, draft_words)
    assert (noise[0, 0] == draft).sum() <= 2
    # the ratio verify's uniforms (`philox_uniform`): key (step, 1 / 2) at
    # (position, 0, id low, id high), the coin's counter at position 0
    for purpose in (1, 2):
        assert philox_word(step, purpose, 0, 0, 0) != coin_words[0]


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
