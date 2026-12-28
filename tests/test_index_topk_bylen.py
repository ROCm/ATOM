# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_INDEX_TOPK_BYLEN without a GPU: what the band's launch refuses, the
addresses it is given, and the kernels' plan (topk_bylen.hip.hpp) in numpy."""

import types

import numpy as np
import pytest
import torch

from atom.model_ops.indexer import topk_bylen as tb

K = tb.TOPK


def band(rows=14, width=tb.WIDTH_MIN, group=7):
    scores = torch.empty(rows, width)  # never touched, so never backed
    ends = torch.empty(rows // group, dtype=torch.int32)
    return scores, group, ends, torch.empty(rows, K, dtype=torch.int32), K


def slots(rows=14, requests=2, keys=1000):
    ints = {"dtype": torch.int32}
    return tb.DecodeSlots(
        torch.empty(keys, **ints),
        torch.empty(requests + 1, **ints),
        torch.empty(rows, **ints),
        torch.empty(rows + 1, **ints),
        torch.empty(rows * K, **ints),
    )


def test_a_decode_band_is_served():
    assert tb.topk_refusal(*band()) is None
    assert tb.topk_refusal(*band(rows=126, group=7)) is None
    assert tb.topk_refusal(*band(rows=5, group=1)) is None


@pytest.mark.parametrize(
    "change",
    [
        lambda b: b.__setitem__(4, 1024),
        lambda b: b.__setitem__(0, b[0].double()),
        lambda b: b.__setitem__(0, b[0][:, : K * 4]),  # a view of a wider plane
        lambda b: b.__setitem__(0, b[0][:, ::2]),
        lambda b: b.__setitem__(2, b[2][:1]),  # an end short
        lambda b: b.__setitem__(2, b[2].long()),
        lambda b: b.__setitem__(1, 4),  # 14 rows are no fours
        lambda b: b.__setitem__(3, b[3][:, : K // 2]),
    ],
)
def test_what_it_refuses(change):
    b = list(band())
    change(b)
    assert tb.topk_refusal(*b)


def test_too_many_rows_and_too_narrow_a_plane():
    assert tb.topk_refusal(*band(rows=133))
    assert tb.topk_refusal(*band(width=tb.WIDTH_MIN - 4))


def test_slots_refused():
    assert slots().refusal(14) is None
    assert slots().refusal(15)
    s = slots()
    s.slots = s.slots.long()
    assert s.refusal(14)
    s = slots()
    s.out = s.out[:-1]
    assert s.refusal(14)


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def kernel(*args):
        seen.append(args)
        return True

    module = types.SimpleNamespace(topk_decode_bylen=kernel)
    monkeypatch.setattr(tb, "_module", lambda: module)
    work = torch.empty(256, dtype=torch.uint8)
    monkeypatch.setattr(tb, "_workspace", lambda *a: work)
    stream = types.SimpleNamespace(cuda_stream=77)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: stream)
    tb.say_refused.cache_clear()
    return seen


def test_addresses_of_a_later_band(calls):
    scores, group, ends, out, k = band(rows=7)
    s = slots(rows=14)
    assert tb.topk_decode(scores, group, ends, out, k, s, first=7)
    (args,) = calls
    assert args[0:3] == (scores.data_ptr(), 7, tb.WIDTH_MIN)
    assert args[3:7] == (ends.data_ptr(), 7, K, out.data_ptr())
    assert args[9] == 77
    # The map's rows start with the band's, its requests and slots do not.
    assert args[10:12] == (s.slots.data_ptr(), s.first.data_ptr())
    assert args[12:14] == (s.request[7:].data_ptr(), s.place[7:].data_ptr())
    assert args[14] == s.out.data_ptr()
    assert s.written == 7


def test_without_a_map_and_with_a_bad_one(calls):
    b = band()
    assert tb.topk_decode(*b) and len(calls[0]) == 10
    s = slots()
    s.request = s.request.long()
    assert tb.topk_decode(*b, s) and len(calls[1]) == 10
    assert s.written == 0  # the launch behind the top-k stays


def test_an_aiter_without_the_kernels(calls, monkeypatch):
    monkeypatch.setattr(tb, "_module", lambda: None)
    assert not tb.topk_decode(*band())
    assert calls == []


STRIDE, BLOCKS, PARTS_MAX, RANK, CAP = 128, 256, 64, 45, 12288


def parts_of(lens):
    """bylen_sample's deal of the filter's blocks."""
    w = np.where(np.array(lens) > K, lens, 0).astype(np.float32)
    keys, m = w.sum(), len(lens)
    lo, hi = keys / BLOCKS, keys / np.float32(BLOCKS - m) * np.float32(1.0001) + 1
    share = lambda t: np.minimum((w * (np.float32(1) / t)).astype(int) + 1, PARTS_MAX)
    for _ in range(6):
        mid = np.float32(0.5) * (lo + hi)
        lo, hi = (lo, mid) if share(mid).sum() <= BLOCKS else (mid, hi)
    return share(hi)


def test_blocks_follow_the_keys():
    rng = np.random.default_rng(3)
    for _ in range(400):
        m = int(rng.integers(1, tb.ROWS_MAX + 1))
        lens = np.exp(rng.uniform(np.log(1), np.log(tb.WIDTH_MAX), m)).astype(int)
        parts = parts_of(lens)
        assert parts.min() >= 1 and parts.sum() <= BLOCKS
        # No block has more than the longest share any deal of whole blocks with a
        # block a row in reserve needs.
        load = np.where(lens > K, lens / parts, 0)
        free = parts < PARTS_MAX
        bound = lens[lens > K].sum() / (BLOCKS - m) * 1.001 + 2
        assert (load[free] <= bound).all()


def test_even_rows_get_even_blocks():
    assert (parts_of([157000] * 63) == 4).all()
    p = parts_of([900000] * 7 + [100000] * 56)
    assert len(set(p[:7])) == 1 and p[0] >= 7 * p[-1]


def test_samples_cover_the_row_and_no_phase_repeats():
    s = np.arange(8192, dtype=np.uint64)
    jitter = ((s * 0x9E3779B1) & 0xFFFFFFFF) >> 25
    assert jitter.max() < STRIDE
    # A row that repeats itself every 2^n columns is read at all of its phases.
    for period in (2, 8, 32, 64, 128):
        seen = np.bincount((s.astype(int) * STRIDE + jitter.astype(int)) % period)
        assert seen.min() > 0.8 * len(s) / period
    # Each sample has a word of its own, and a thread no two within 1,023.
    t, m = s.astype(int) % 1024, s.astype(int) // 1024
    place = ((m >> 2) * 1024 + t) * 4 + (m & 3)
    assert sorted(place) == list(range(8192))
    assert (place // 4 % 1024 == t).all()


def test_the_rank_leaves_room_on_both_sides():
    """Poisson tails: fewer than k candidates, more than the list holds."""
    from math import exp, lgamma, log

    def pmf(n, mean):
        return exp(n * log(mean) - mean - lgamma(n + 1))

    short = sum(pmf(n, K / STRIDE) for n in range(RANK, 200))
    over = sum(pmf(n, CAP / STRIDE) for n in range(RANK))
    assert short < 1e-8 and over < 1e-8
