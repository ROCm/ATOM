# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark Markov op's cut rule on the CPU: a model of
`top_k_radix_select.high_byte_cut` / `low_byte_cut` over counts taken as the
kernels take them -- each wave under its head block's reach, so the row's
reach digit rd may hold keys out of reach -- against the exact top-n of the
keys in reach, on rows built to land the cut in rd (`reach_digit_rows`,
which `test_dspark_markov_sample` runs on the GPU); and a model of
`q_sample_device._top_p_floor` against top-p's kept set, on rows built to
land the floor past the offset pass's last bin (`far_floor_rows`, run on the
GPU alike); and the ``survivors`` form -- the rule over the tiles' largest
keys (every live one counted, out of reach in rd and below it among them:
`out_of_reach_rows`) a floor, the keys at or above it in the tiles reaching
it its survivors, their n largest with the floor their reach -- against the
planes forms' selection, on rows built to land the floor in each case
(`survivor_rows`, run on the GPU alike)."""

import itertools
import math

import numpy as np
import torch

from atom.model_ops.spec_sampling.draft.unit_plan import (
    BLOCK_IDS,
    MAX_NUM_SURVIVORS,
    SURVIVORS_PER_RECORD,
    THREADS,
    keys_per_thread,
)

#: `q_sample_device.MAX_GAP` and
#: `markov_logits_and_tile_stats.MASKED_KEY`.
MAX_GAP = 19.0
MASKED_KEY = 0x007F
#: The rows' top-k: past every key above rd and inside rd (split there),
#: past every key in reach, inside the keys above rd, and the store width.
REACH_DIGIT_TOP_K = (25, 40, 15, 0)
#: The ids of `reach_digit_rows`: the max, keys above rd, keys in rd in
#: reach (block 1), keys in rd out of reach (block 1, counted under block
#: 1's reach), and every other id far below.
_MAX_ID = 5
_ABOVE = range(100, 120)
_IN_REACH = range(BLOCK_IDS, BLOCK_IDS + 10)
_OUT_OF_REACH = range(BLOCK_IDS + 108, BLOCK_IDS + 208)


def reach_digit_rows(vocab_size: int) -> torch.Tensor:
    """``(len(REACH_DIGIT_TOP_K), vocab_size)`` bf16 logits (at temperature
    1) whose cut, under `REACH_DIGIT_TOP_K`, lies in the row's reach digit
    rd, whose bin the first pass counts past the keys in reach."""
    row = torch.full((vocab_size,), -100.0)
    row[_MAX_ID] = 10.0
    row[list(_ABOVE)] = 1.0
    row[list(_IN_REACH)] = -8.5
    row[list(_OUT_OF_REACH)] = -12.0
    return row.expand(len(REACH_DIGIT_TOP_K), -1).to(torch.bfloat16)


#: `q_sample_device.MASS_FRAC_BITS` and `_MAX_KEY_DISTANCE`: a top-p mass's
#: fraction bits, the offset pass's last bin.
MASS_FRAC_BITS = 40
FAR = 255
#: The top-p of `far_floor_rows`: a floor the offset pass finds, then floors
#: past its last bin, from just past it to deep in the tail.
FAR_FLOOR_TOP_P = (0.3, 0.5, 0.9, 0.99)
#: `far_floor_rows`' finite ids: spaced over many statistics tiles, no
#: more than the widest store holds, so every one is selected.
_FAR_IDS = range(0, 97 * 1000, 97)


def far_floor_rows(vocab_size: int) -> torch.Tensor:
    """``(len(FAR_FLOOR_TOP_P), vocab_size)`` bf16 logits (at temperature
    1): `_FAR_IDS` evenly over a span through zero, where a key a bin covers
    a sliver of the span, so the selected keys run far past the offset pass's
    last bin; every other id -inf, so the selected mass is the row's Z."""
    row = torch.full((vocab_size,), float("-inf"))
    row[list(_FAR_IDS)] = torch.linspace(0.4, -0.4, len(_FAR_IDS))
    return row.expand(len(FAR_FLOOR_TOP_P), -1).to(torch.bfloat16)


def _histogram(digits: np.ndarray, units: np.ndarray) -> np.ndarray:
    mass = np.zeros(256, dtype=np.int64)
    np.add.at(mass, digits, units)
    return mass


def top_p_mass(bound: float) -> int:
    """`q_sample_device._top_p_mass` of top-p's fp64 fixed-point ``bound``:
    the least mass reaching it, a mass below 2^53 exact in fp64; 0 where
    ``bound`` is at most 0, past every mass where it is past 2^62 or NaN."""
    if not bound <= 2.0**62:
        return 2**63 - 1
    return math.ceil(max(bound, 0.0))


def _first_dropped(mass: np.ndarray, above0: int, bound: int, inclusive: bool):
    """`q_sample_device._first_from_top`: the largest digit holding
    mass whose
    mass above (plus ``above0``, plus its own where ``inclusive``) reaches
    ``bound`` (`top_p_mass`), -1 if none."""
    above = above0
    for d in range(255, -1, -1):
        reach = above + mass[d] if inclusive else above
        if mass[d] > 0 and reach >= bound:
            return d
        above += int(mass[d])
    return -1


def top_p_floor_plan(keys: np.ndarray, units: np.ndarray, bound: int):
    """`q_sample_device._top_p_floor` over the selected ``keys``
    and their
    fixed-point masses ``units``, top-p's least mass ``bound``
    (`top_p_mass`): (branch, floor), ``offset`` where the
    offset pass places the floor, ``far`` where it lies in that pass's last
    bin and the radix passes over its keys place it."""
    below = keys.max() - keys
    far = below >= FAR
    mass = _histogram(np.where(far, 0, FAR - below), units)
    d = _first_dropped(mass, 0, bound, False)
    if d >= 0:
        return "offset", int(keys.max()) - FAR + 1 + d
    above, last = int(mass[1:].sum()), int(mass[0])
    if not (last > 0 and above + last >= bound):
        return "offset", 0
    hi = _histogram(keys[far] >> 8, units[far])
    b1 = _first_dropped(hi, above, bound, True)
    in_b1 = far & (keys >> 8 == b1)
    lo = _histogram(keys[in_b1] & 255, units[in_b1])
    d = _first_dropped(lo, above + int(hi[b1 + 1 :].sum()), bound, False)
    return "far", (b1 << 8 | d) + 1 if d >= 0 else b1 << 8


def _top_p_oracle(keys: np.ndarray, units: np.ndarray, bound: float):
    """Top-p's kept entries: a key group while the mass of the keys above it
    is below ``bound``."""
    groups, at = np.unique(keys, return_inverse=True)
    mass = np.zeros(groups.size, dtype=np.int64)
    np.add.at(mass, at, units)
    above = np.cumsum(mass[::-1])[::-1] - mass
    return above[at].astype(np.float64) < bound


def _key16(x: np.ndarray) -> np.ndarray:
    bits = x.astype(np.float32).view(np.int32)
    key = np.where(bits < 0, ~bits, bits | np.int32(-(2**31)))
    return (key.view(np.uint32) >> 16).astype(np.int64)


def _reach(max_logit: float, temp: float) -> int:
    gap = np.float32(max_logit) - np.float32(MAX_GAP) * np.float32(temp)
    return max(int(_key16(np.array([gap]))[0]), MASKED_KEY + 1)


def _first_pass(keys: np.ndarray, logits: np.ndarray, temp: float) -> np.ndarray:
    """The first pass's 256 bins: each key at or above its block's reach."""
    hist = np.zeros(256, dtype=np.int64)
    for start in range(0, keys.size, BLOCK_IDS):
        block = slice(start, start + BLOCK_IDS)
        reach_w = _reach(float(logits[block].max()), temp)
        counted = keys[block][keys[block] >= reach_w]
        hist += np.bincount(counted >> 8, minlength=256)
    return hist


def _digit(hist: np.ndarray, need: int) -> tuple[int, int]:
    """`top_k_radix_select.radix_digit_of_rank`: (the digit of the need-th
    largest, still to take in it), (0, 0) where the bins hold fewer."""
    above = 0
    for b in range(255, -1, -1):
        if above < need <= above + hist[b]:
            return b, need - above
        above += hist[b]
    return 0, 0


def cut_rule(keys: np.ndarray, hist: np.ndarray, reach: int, cap: int):
    """`top_k_radix_select.high_byte_cut` / `low_byte_cut` over ``keys``,
    the first pass's bins ``hist`` (keys at or above each wave's reach, at
    most ``reach``): (branch, cut, need, n), ``beyond`` where the cut lies
    above rd, ``in_rd`` where it lies in rd (split there), ``all`` where
    every key in reach is taken."""
    rd = reach >> 8
    over = int(hist[rd + 1 :].sum())
    if cap < over:
        d1, need1 = _digit(hist, cap)
    else:
        d1, need1 = rd, cap - over
    lo = max(reach, d1 << 8)
    inside = keys[(keys >= lo) & (keys < (d1 + 1) << 8)]
    low = np.bincount(inside & 255, minlength=256)
    total2 = int(low.sum())
    if need1 == 0:
        return "beyond" if cap < over else "in_rd", (d1 << 8) | 255, 0, cap
    if need1 <= total2:
        d2, need = _digit(low, need1)
        return "beyond" if cap < over else "in_rd", (d1 << 8) | d2, need, cap
    return "all", reach, None, cap - need1 + total2


def cut_plan(keys: np.ndarray, logits: np.ndarray, temp: float, cap: int):
    """The kernels' (branch, cut, need, n) of a row (`cut_rule`), its first
    pass under each head block's reach."""
    reach = _reach(float(logits.max()), temp)
    return cut_rule(keys, _first_pass(keys, logits, temp), reach, cap)


def _taken(keys: np.ndarray, cut: int, need) -> np.ndarray:
    """The ids the cut takes: above it, then the first ``need`` at it."""
    at = np.flatnonzero(keys == cut)
    ties = at if need is None else at[:need]
    return np.union1d(np.flatnonzero(keys > cut), ties)


def _oracle(keys: np.ndarray, logits: np.ndarray, temp: float, cap: int):
    """The n largest keys in reach, equal keys lowest id first."""
    reach = _reach(float(logits.max()), temp)
    ids = np.flatnonzero(keys >= reach)
    order = np.lexsort((ids, -keys[ids]))
    return np.sort(ids[order[:cap]])


#: `q_select_and_sample`'s split launch: a unit of a C-way split takes
#: plane_ids / C ids (`keys_per_thread` of them a thread, `THREADS` threads),
#: a wave 64 threads.
_WAVE_IDS = 64


def _split_plan(
    keys: np.ndarray, logits: np.ndarray, temp: float, cap: int, num_units: int
):
    """The split launch's taken ids over ``num_units`` units, unit by unit
    and wave by wave as the kernels count: each wave's first pass under its
    own block's reach, the units' rows summed, the cut from `high_byte_cut` /
    `low_byte_cut`'s rule, each unit's keys above the cut and at it, and the
    ties at the cut handed out over the units in order."""
    kt = keys_per_thread(-(-keys.size // num_units))
    unit_ids = kt * THREADS
    reach = _reach(float(logits.max()), temp)
    hist = np.zeros(256, dtype=np.int64)
    for start in range(0, keys.size, kt * _WAVE_IDS):
        wave = slice(start, start + kt * _WAVE_IDS)
        block = (start // BLOCK_IDS) * BLOCK_IDS
        reach_w = _reach(float(logits[block : block + BLOCK_IDS].max()), temp)
        k = keys[wave]
        hist += np.bincount(k[k >= reach_w] >> 8, minlength=256)
    _, cut, need, _ = cut_rule(keys, hist, reach, cap)
    taken, ties_before = [], 0
    for start in range(0, keys.size, unit_ids):
        ids = np.arange(start, min(start + unit_ids, keys.size))
        k = keys[ids]
        taken.append(ids[k > cut])
        at = ids[k == cut]
        room = at.size if need is None else max(need - ties_before, 0)
        taken.append(at[:room])
        ties_before += at.size
    return np.sort(np.concatenate(taken))


def _degenerate_rows(vocab_size: int, rng) -> list:
    """A plateau row (a few values, many ids each, the max on a few) and a
    masked row (all but a few tiles at -inf)."""
    plateau = rng.choice(np.float32([12.5, 14.0, 15.125, 15.4375, 16.875]), vocab_size)
    masked = np.full(vocab_size, -np.inf, dtype=np.float32)
    live = rng.choice(vocab_size // 64, 8, replace=False)
    for t in live:
        masked[t * 64 : t * 64 + 64] = rng.normal(13.0, 2.0, 64)
    return [plateau.astype(np.float32), masked]


def test_the_split_takes_the_same_ids_at_every_c():
    """The kernels' counting split C ways, unit by unit and wave by wave,
    takes the oracle's ids at every C, on plateau and masked rows: the rule
    itself does not depend on the split."""
    vocab, width = 129280, 1024
    rng = np.random.default_rng(5)
    for logits in _degenerate_rows(vocab, rng):
        logits = torch.from_numpy(logits).to(torch.bfloat16).float().numpy()
        keys = np.where(np.isfinite(logits), _key16(logits), MASKED_KEY)
        for cap in (1, 50, width):
            want = _oracle(keys, logits, 1.0, cap)
            for num_units in (1, 2, 4, 8, 16):
                got = _split_plan(keys, logits, 1.0, cap, num_units)
                np.testing.assert_array_equal(
                    got, want, err_msg=f"num_units {num_units} cap {cap}"
                )


def test_the_reach_digit_rows_land_the_cut_in_each_branch():
    """The rows `test_dspark_markov_sample` runs reach every branch of the
    rule, the first pass's rd bin holding keys out of reach."""
    vocab, width = 129280, 1024
    logits = reach_digit_rows(vocab).float().numpy()
    branches = []
    for r, top_k in enumerate(REACH_DIGIT_TOP_K):
        keys = _key16(logits[r])
        reach = _reach(float(logits[r].max()), 1.0)
        rd = reach >> 8
        assert _first_pass(keys, logits[r], 1.0)[rd] > np.count_nonzero(
            (keys >= reach) & (keys >> 8 == rd)
        )
        cap = min(top_k, width) if top_k > 0 else width
        branches.append(cut_plan(keys, logits[r], 1.0, cap)[0])
    assert branches == ["in_rd", "all", "beyond", "all"]


def test_the_rule_takes_exactly_the_top_n_in_reach():
    """On the reach digit rows and on random ones, at every cap: the cut and
    need take the oracle's set, n of them."""
    vocab, width = 20000, 1024
    rng = np.random.default_rng(3)
    rows = [reach_digit_rows(vocab).float().numpy()[0]]
    rows += [rng.normal(0, 4, vocab).astype(np.float32) for _ in range(3)]
    rows += [np.round(rng.normal(0, 3, vocab)).astype(np.float32)]
    for logits in rows:
        logits = torch.from_numpy(logits).to(torch.bfloat16).float().numpy()
        keys = _key16(logits)
        for cap in (1, 15, 25, 40, 300, width):
            _, cut, need, n = cut_plan(keys, logits, 1.0, cap)
            want = _oracle(keys, logits, 1.0, cap)
            got = _taken(keys, cut, need)
            assert n == want.size, (cap, n, want.size)
            np.testing.assert_array_equal(got, want)


def _selected_masses(logits: np.ndarray, top_p: float):
    """The selected keys (every finite id), their fixed-point masses at
    temperature 1 and top-p's fixed-point bound over the row's Z."""
    live = np.isfinite(logits)
    w = np.exp(logits[live].astype(np.float64) - logits[live].max())
    units = np.floor(w * 2.0**MASS_FRAC_BITS).astype(np.int64)
    return _key16(logits[live]), units, top_p * w.sum() * 2.0**MASS_FRAC_BITS


def test_the_far_floor_rows_reach_each_branch_of_top_p():
    """The rows `test_dspark_markov_sample` runs place the floor in the
    offset pass and past its last bin, and either way keep top-p's set."""
    logits = far_floor_rows(129280).float().numpy()
    branches = []
    for r, top_p in enumerate(FAR_FLOOR_TOP_P):
        keys, units, bound = _selected_masses(logits[r], top_p)
        branch, floor = top_p_floor_plan(keys, units, top_p_mass(bound))
        branches.append(branch)
        np.testing.assert_array_equal(keys >= floor, _top_p_oracle(keys, units, bound))
    assert branches == ["offset", "far", "far", "far"]


def test_the_top_p_floor_keeps_exactly_top_ps_set():
    """On random rows, peaked, flat and tied, at every top-p: the offset
    pass, and the radix passes past its last bin, keep the oracle's set."""
    rng = np.random.default_rng(9)
    rows = [rng.normal(0, s, 900).astype(np.float32) for s in (0.05, 0.5, 3.0)]
    rows += [np.round(rng.normal(0, 2, 900)).astype(np.float32)]
    rows += [np.linspace(1.0, -1.0, 900, dtype=np.float32)]
    for logits in rows:
        logits = torch.from_numpy(logits).to(torch.bfloat16).float().numpy()
        for top_p in (0.05, 0.3, 0.6, 0.9, 0.999):
            keys, units, bound = _selected_masses(logits, top_p)
            _, floor = top_p_floor_plan(keys, units, top_p_mass(bound))
            want = _top_p_oracle(keys, units, bound)
            np.testing.assert_array_equal(keys >= floor, want, err_msg=f"{top_p}")


def test_the_top_p_mass_reaches_the_fp64_bound_exactly():
    """`top_p_mass` against the fp64 rule it stands for: a mass below 2^53
    reaches the fp64 bound exactly where it is at least `top_p_mass`, on
    bounds off the integers and on them, an ulp either side of each, near
    2^53 and 2^62, at zero, negative, infinite and NaN, and on masses either
    side of each bound's least mass."""
    bounds = [float("nan"), float("inf"), float("-inf"), -3.75, -0.0, 0.0]
    on_and_off_integers = (0.3, 2.5, 7.0, 1234.25, 0.9 * 37.5 * 2.0**MASS_FRAC_BITS)
    for b in on_and_off_integers + (2.0**53 - 3, 2.0**53, 2.0**62):
        bounds += [float(np.nextafter(b, -np.inf)), b, float(np.nextafter(b, np.inf))]
    for bound in bounds:
        least = top_p_mass(bound)
        masses = {0, 1, 3, 2**52 + 1, 2**53 - 1}
        masses |= {least + step for step in (-2, -1, 0, 1, 2)}
        for mass in sorted(m for m in masses if 0 <= m < 2**53):
            assert (float(mass) >= bound) == (mass >= least), (bound, mass, least)


# ---- the survivors form: the floor, the survivors, their selection ----------

#: A statistics tile's ids (`markov_tile_gemv.tile_ids`): a wave64's, a
#: wave32's.
IDS_PER_TILE = (64, 32)
#: The top-k of `survivor_rows` (0: the store's width).
SURVIVOR_TOP_K = (40, 40, 0, 0)
#: `survivor_rows`' live keys 64 ids apart: a tile of either width each.
_TILE_STRIDE = 64
#: The top-k of `overflow_rows` (0: the store's width).
OVERFLOW_TOP_K = (0, 2)
#: The top-k of `out_of_reach_rows`: the cut above the reach digit; exactly
#: the tiles above it (none to take in it); split in it; every tile in
#: reach.
OUT_OF_REACH_TOP_K = (15, 21, 25, 40)


def survivor_rows(vocab_size: int) -> torch.Tensor:
    """``(len(SURVIVOR_TOP_K), vocab_size)`` bf16 logits (at temperature 1)
    landing the survivors form's floor (`survivor_floor`) in each case: one key a
    tile, the top-k-th largest the floor, more tiles in reach below it;
    exactly top-k tiles' largest keys above the reach digit, the floor that
    digit's last key; fewer tiles in reach than the store holds, the floor
    the reach; every id alike, its survivors past `MAX_NUM_SURVIVORS`."""
    rows = torch.full((len(SURVIVOR_TOP_K), vocab_size), -100.0)
    tiles = torch.arange(1, 151) * _TILE_STRIDE
    rows[0, tiles[:40]] = torch.linspace(5.0, 1.1, 40)
    rows[0, tiles[50:150]] = 0.0
    rows[1, 0] = 10.0
    rows[1, tiles[:39]] = 1.0
    rows[1, tiles[50:150]] = -8.5
    rows[2, 0] = 10.0
    rows[2, tiles[:20]] = -5.0
    rows[3] = 1.0
    return rows.to(torch.bfloat16)


def out_of_reach_rows(vocab_size: int) -> torch.Tensor:
    """``(len(OUT_OF_REACH_TOP_K), vocab_size)`` bf16 logits (at temperature
    1), a live key a tile: the max and 20 tiles above the reach digit rd, 10
    in rd in reach, 100 in rd out of reach, every other tile out of reach
    below rd -- tiles `markov_candidate_tiles` counts past the reach."""
    row = torch.full((vocab_size,), -100.0)
    tiles = torch.arange(1, 131) * _TILE_STRIDE
    row[0] = 10.0
    row[tiles[:20]] = 1.0
    row[tiles[20:30]] = -8.5
    row[tiles[30:130]] = -12.0
    return row.expand(len(OUT_OF_REACH_TOP_K), -1).to(torch.bfloat16)


def overflow_rows(vocab_size: int) -> torch.Tensor:
    """``(len(OVERFLOW_TOP_K), vocab_size)`` bf16 logits (at temperature 1)
    whose candidate tiles hold survivors past their records
    (`SURVIVORS_PER_RECORD`), a row's survivors within `MAX_NUM_SURVIVORS`:
    a tile every id of it, one three and one two, the floor the reach; past
    the top-k, five tied keys of one lane group and four of four lane
    groups, the floor the second tile's largest key."""
    rows = torch.full((len(OVERFLOW_TOP_K), vocab_size), -100.0)
    rows[0, 5 * _TILE_STRIDE : 6 * _TILE_STRIDE] = torch.linspace(1.0, 3.0, 64)
    rows[0, 9 * _TILE_STRIDE + torch.tensor([0, 9, 20])] = 2.0
    rows[0, 12 * _TILE_STRIDE + torch.tensor([3, 30])] = 2.5
    rows[1, 3 * _TILE_STRIDE + torch.arange(5)] = 6.0
    rows[1, 7 * _TILE_STRIDE + torch.tensor([1, 8, 16, 24])] = 5.0
    rows[1, 11 * _TILE_STRIDE] = 1.0
    return rows.to(torch.bfloat16)


def _tile_keys(keys: np.ndarray, ids_per_tile: int) -> np.ndarray:
    """Each ``ids_per_tile``-id tile's largest key (a last tile's ids past
    the row none)."""
    padded = np.zeros(-(-keys.size // ids_per_tile) * ids_per_tile, dtype=keys.dtype)
    padded[: keys.size] = keys
    return padded.reshape(-1, ids_per_tile).max(axis=1)


def _tile_hist(tile_keys: np.ndarray, low: int) -> np.ndarray:
    """The first pass's 256 bins over the tiles' largest keys at or above
    ``low``."""
    return np.bincount(tile_keys[tile_keys >= low] >> 8, minlength=256)


def survivor_floor(
    keys: np.ndarray, logits: np.ndarray, temp: float, cap, ids_per_tile
):
    """`markov_candidate_tiles`' floor of a sampled row: `cut_rule` over its
    tiles' largest keys, every live one counted (at or above `MASKED_KEY` +
    1, before the row's reach is known). -> (branch, floor)."""
    reach = _reach(float(logits.max()), temp)
    tile_keys = _tile_keys(keys, ids_per_tile)
    hist = _tile_hist(tile_keys, MASKED_KEY + 1)
    branch, floor, _, _ = cut_rule(tile_keys, hist, reach, cap)
    return branch, floor


def survivor_ids(keys: np.ndarray, floor: int, ids_per_tile: int) -> np.ndarray:
    """`markov_survivors`' survivors of a row: in each candidate tile (its
    largest key at or above ``floor``), the ids at or above it, in id
    order."""
    candidate = np.repeat(_tile_keys(keys, ids_per_tile) >= floor, ids_per_tile)
    return np.flatnonzero(candidate[: keys.size] & (keys >= floor))


def survivors_past_records(keys: np.ndarray, floor: int, ids_per_tile: int):
    """`markov_survivors`' survivors of a row past their tile's record (its
    first `SURVIVORS_PER_RECORD` in id order): the ids it stores in place in
    the planes, each with the rest of its lane's runs."""
    ids = survivor_ids(keys, floor, ids_per_tile)
    tiles = ids // ids_per_tile
    places = np.arange(ids.size) - np.searchsorted(tiles, tiles)
    return ids[places >= SURVIVORS_PER_RECORD]


def survivors_top_n(keys: np.ndarray, floor: int, cap: int, ids_per_tile: int):
    """`survivor_select_and_sample`'s selection: the survivors' n largest,
    ``floor`` their reach (`cut_rule`, equal keys lowest id first). -> (ids,
    n)."""
    ids = survivor_ids(keys, floor, ids_per_tile)
    survivors = keys[ids]
    hist = np.bincount(survivors >> 8, minlength=256)
    _, cut, need, n = cut_rule(survivors, hist, floor, cap)
    return ids[_taken(survivors, cut, need)], n


def test_the_survivor_rows_land_the_floor_in_each_case():
    """The rows `test_dspark_markov_survivors` runs land the floor in each case
    at either tile width: the top-k-th largest key, the reach digit's last
    key, the reach, and survivors past `MAX_NUM_SURVIVORS`."""
    vocab, width = 129280, 1024
    logits = survivor_rows(vocab).float().numpy()
    keys = [_key16(row) for row in logits]
    reach = [_reach(float(row.max()), 1.0) for row in logits]
    want_floors = [np.sort(keys[0])[-40], reach[1] | 255, reach[2], None]
    for ids_per_tile in IDS_PER_TILE:
        cases = []
        for r, top_k in enumerate(SURVIVOR_TOP_K):
            cap = top_k if top_k > 0 else width
            branch, floor = survivor_floor(keys[r], logits[r], 1.0, cap, ids_per_tile)
            assert want_floors[r] in (None, floor), (r, floor)
            cases.append((branch, survivor_ids(keys[r], floor, ids_per_tile).size))
        assert cases == [("beyond", 40), ("in_rd", 40), ("all", 21), ("beyond", vocab)]
        assert cases[-1][1] > MAX_NUM_SURVIVORS


def test_the_overflow_rows_put_survivors_past_their_records():
    """The rows `test_dspark_markov_survivors` runs put survivors past their
    tiles' records at either tile width, every row's survivors within
    `MAX_NUM_SURVIVORS`: the floor the reach, then the second tile's key."""
    vocab, width = 129280, 1024
    logits = overflow_rows(vocab).float().numpy()
    want_past = {64: 62 + 1, 32: 2 * 30 + 1}
    for ids_per_tile in IDS_PER_TILE:
        cases = []
        for row, top_k in zip(logits, OVERFLOW_TOP_K):
            keys = _key16(row)
            cap = top_k if top_k > 0 else width
            branch, floor = survivor_floor(keys, row, 1.0, cap, ids_per_tile)
            past = survivors_past_records(keys, floor, ids_per_tile)
            survivors = survivor_ids(keys, floor, ids_per_tile)
            cases.append((branch, survivors.size, past.size))
        assert cases == [("all", 69, want_past[ids_per_tile]), ("beyond", 9, 3 + 2)]
        assert max(survivors for _, survivors, _ in cases) <= MAX_NUM_SURVIVORS


def test_counting_tiles_out_of_reach_cuts_where_the_reach_does():
    """`markov_candidate_tiles` counts every live tile, the reach digit rd
    and the bins below it holding tiles out of reach (`out_of_reach_rows`):
    at a cut above rd, in rd with none to take there, split in rd and at the
    reach, its cut, need and n -- the floor at or above the reach -- and its
    candidate tiles are those of counting the tiles in reach alone."""
    vocab = 129280
    logits = out_of_reach_rows(vocab).float().numpy()
    for ids_per_tile in IDS_PER_TILE:
        cases = []
        for row, cap in zip(logits, OUT_OF_REACH_TOP_K):
            keys = _key16(row)
            reach = _reach(float(row.max()), 1.0)
            tile_keys = _tile_keys(keys, ids_per_tile)
            out_of_reach = (tile_keys > MASKED_KEY) & (tile_keys < reach)
            assert (out_of_reach & (tile_keys >> 8 == reach >> 8)).any()
            assert (out_of_reach & (tile_keys >> 8 < reach >> 8)).any()
            got = cut_rule(tile_keys, _tile_hist(tile_keys, MASKED_KEY + 1), reach, cap)
            want = cut_rule(tile_keys, _tile_hist(tile_keys, reach), reach, cap)
            assert got == want, (cap, got, want)
            assert got[1] >= reach, (cap, got[1], reach)
            cases.append((got[0], got[2] == 0))
        assert cases == [
            ("beyond", False),
            ("in_rd", True),
            ("in_rd", False),
            ("all", False),
        ]


def test_the_survivors_selection_takes_the_rows_top_n():
    """On random rows (NaN and -inf columns among them), tied, plateau and
    masked ones, the survivor rows, a row with tiles out of reach in and
    below the reach digit and a vocabulary off the tiles, at every
    temperature, cap and tile width: the survivors' selection at the floor
    takes the row's n largest in reach, the planes forms' selection; every
    floor above the padding key 0, every live key at or above
    `MASKED_KEY`."""
    rng = np.random.default_rng(11)
    rows = [rng.normal(0, s, 20000).astype(np.float32) for s in (0.5, 4.0)]
    rows += [np.round(rng.normal(0, 3, 20001)).astype(np.float32)]
    holed = rng.normal(0, 4, 20000).astype(np.float32)
    holed[rng.choice(20000, 300, replace=False)] = np.nan
    holed[rng.choice(20000, 300, replace=False)] = -np.inf
    rows += [holed, *_degenerate_rows(20000, rng)]
    rows += list(survivor_rows(20000).float().numpy())
    rows += [out_of_reach_rows(20000).float().numpy()[0]]
    for logits in rows:
        logits = torch.from_numpy(logits).to(torch.bfloat16).float().numpy()
        # the first launch's rare path: NaN to -inf
        logits = np.where(np.isnan(logits), -np.inf, logits)
        keys = _key16(logits)
        assert keys.min() >= MASKED_KEY
        for temp, cap, ids_per_tile in itertools.product(
            (0.5, 1.0, 2.0), (1, 15, 40, 300, 1024), IDS_PER_TILE
        ):
            _, floor = survivor_floor(keys, logits, temp, cap, ids_per_tile)
            assert floor > MASKED_KEY, floor
            got, n = survivors_top_n(keys, floor, cap, ids_per_tile)
            want = _oracle(keys, logits, temp, cap)
            assert n == want.size, (temp, cap, ids_per_tile, n, want.size)
            np.testing.assert_array_equal(got, want, err_msg=f"{temp} {cap}")


def test_a_floor_one_key_higher_takes_one_key_fewer():
    """The positive control: on the survivor row whose floor is its
    top-k-th largest key, a floor one key higher drops that key."""
    logits = survivor_rows(129280).float().numpy()[0]
    keys = _key16(logits)
    cap = SURVIVOR_TOP_K[0]
    want = _oracle(keys, logits, 1.0, cap)
    for ids_per_tile in IDS_PER_TILE:
        _, floor = survivor_floor(keys, logits, 1.0, cap, ids_per_tile)
        got, n = survivors_top_n(keys, floor + 1, cap, ids_per_tile)
        assert n == cap - 1 and got.size == cap - 1
        assert np.isin(got, want).all()
