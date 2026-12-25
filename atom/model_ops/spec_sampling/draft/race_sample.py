# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race draft: a lossless DSpark Markov block sampled with no selection.

The default targets are ``DEFAULT_RACE_ARCHS``. gfx1250 needs an explicit
opt-in. ``race_disabled_reason`` handles the deployment switch, while
``race_plan.race_unsupported_reason`` checks sharding and hardware. V4.1
meets the ``RACE_REF_SHARD`` limit at TP8. At TP2 or TP4, or with
``ATOM_SPEC_LOSSLESS_RACE=0``, the draft uses top-n sampling.

Only blocks of up to `race_max_rows` rows race: past it the
dense logits it writes and the verify reads cost more than the selection
they save, and the block takes the top-n draft. Which blocks race is one
predicate of the block's ``running_bs`` over one bound
(`race_takes_block` over `RaceWork.race_rows`), taken by both the host's
staging (`DraftQStaging`, which stages each raced request's race rows, its
slot in the race's own slot map) and the draft head; the verify reads the
race rows of exactly the requests staged so.

q is ``softmax(l / T)`` over the WHOLE vocab, ``l`` the Markov logits -- no
reach cut, no top-n, no top-k / top-p on the draft side (the verify still
filters the target: p_f is `Sampler`'s) -- and a token is drawn by the
exponential race ``x = argmax_v ((l_v - M) / T - log E_v)``, ``E_v ~ Exp(1)``
keyed by (seed, position, row, global id) (`_race_noise`: Philox4x32 at that
counter), which is a draw from q. Everything
is taken relative to a max, so it holds at any sampled temperature: a tile
keys ``(l - m) / T - log E`` on its own max ``m``, and the tiles and then the
ranks combine with ``(m - M) / T`` added (0 at the max). Each TP rank races
its own vocab shard; the ranks then exchange one record a row (its best key
and id, ``l`` there, its shard's max ``l`` and ``sum exp((l - max) / T)``),
from which every rank alike takes the winner, the row's max ``M``, ``log Z``
and ``q(x) = exp((l_x - M) / T - log Z)``. No rank ever holds a q row: the
verify reads this rank's shard of ``l`` back (`RaceStore.logits`, by race
row) with ``(M, log Z)``, and forms ``q`` by the same expression. The fused
V4.1 draft head (``deepseek_v41/mono/kernels/draft_head``, ``race``) races
the same way on tasks that are these tiles (``BLOCK_V`` ids of the shard
each): from the same logits and seed it draws the same ids bit for bit
(`race_check_block` checks it, ``ATOM_SPEC_LOSSLESS_RACE_CHECK``).

Per position one launch (`_race_step`): the previous position's winner from
the ranks' records, the Markov GEMV, ``l`` stored, each tile's race best and
``(max, sum exp)``; the last program of a row tile reduces the tiles into
the rank's record, which the ranks all-gather (one small all-gather a
position, aiter's custom one wherever the TP group has it,
`race_custom_gather`) before the next launch. One closing launch
(`_race_last`, one program for a served block) takes the last position's winner.
Each position's q row in the `SparseQStore` is one entry, the draft (id,
q(x)), so the verify's renorm and accept tests read it as they read any
store; only the residual and the block rule's masses need the dense q
(`race_verify`).

CUDA-graph safe: seed, temperatures and both row bases are device memory,
the grid comes from static shapes, counters reset in the launch that
consumes them.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from atom.model_ops.dspark_markov_stage1 import (
    BLOCK_K,
    BLOCK_V,
    markov_launch_geometry,
    markov_logits_tile_of,
)
from atom.model_ops.packed_argmax import EMPTY_K, pack_max_id, unpack_id
from atom.model_ops.spec_sampling.targets import DEFAULT_RACE_ARCHS
from atom.sampling_params import SAMPLER_EPS
from atom.utils import envs

#: Words of a rank's record a row, 5 used: its best key (relative to its
#: shard's max), that id, ``l`` at it, the shard's max ``l`` and its
#: ``sum exp((l - max) / T)``; padded to 8.
REC = 8
_REC = tl.constexpr(REC)
#: Words of a tile's statistics a row: max ``l``, ``sum exp((l - max) / T)``,
#: its best key (relative to that max) and that id.
TILE_STATS = 4
_TILE_STATS = tl.constexpr(TILE_STATS)
_EPS = tl.constexpr(SAMPLER_EPS)
_NO_ID = tl.constexpr(2147483647)


#: The most rows a block races on the `RACE_REF_SHARD`-id vocab shard it was
#: measured on (``ATOM_SPEC_LOSSLESS_RACE_MAX_BS`` overrides).
#: TP8 DSv4.1 on MI355X, draft + verify GPU time a step, top-n vs race (us):
#: 1 row 173 / 124, 8 rows 178 / 146, 16 rows 192 / 173, 24 rows 200 / 251,
#: 64 rows 228 / 385 -- past 16 rows the race's launch tiles grow and its dense
#: logits (written, then read by the verify) outweigh the selection they save.
RACE_MAX_ROWS = 16


def race_disabled_reason(arch: str | None) -> str | None:
    """Explain the deployment switch independently of shape eligibility."""
    enabled = envs.ATOM_SPEC_LOSSLESS_RACE
    if enabled is None:
        if arch in DEFAULT_RACE_ARCHS:
            return None
        defaults = ", ".join(DEFAULT_RACE_ARCHS)
        return (
            f"Race defaults to {defaults}. "
            f"Set ATOM_SPEC_LOSSLESS_RACE=1 to enable it on {arch}"
        )
    return None if enabled else "ATOM_SPEC_LOSSLESS_RACE is disabled"


def race_enabled(arch: str | None) -> bool:
    """Whether ``race_disabled_reason`` returns None for this architecture."""
    return race_disabled_reason(arch) is None


def race_max_rows() -> int:
    """The most rows a block races: ``ATOM_SPEC_LOSSLESS_RACE_MAX_BS`` where
    set, else `RACE_MAX_ROWS`, measured on the `RACE_REF_SHARD`-id shard. The
    race arms only on shards no wider than that
    (`race_plan.race_unsupported_reason`), so the bound needs no
    scaling by shard width. A bound only: every request is verified by the
    draft that drew it, so it moves speed, not the distribution."""
    rows = envs.ATOM_SPEC_LOSSLESS_RACE_MAX_BS
    if rows is not None:
        return rows
    return RACE_MAX_ROWS


class RaceStore(NamedTuple):
    """The dense draft q the race verify reads, by race row (a raced
    request's slot in the race's slot map, a row a draft position): this
    rank's shard of the Markov logits ``l``, and the whole row's max ``M``
    and ``log Z`` (``Z = sum exp((l - M) / T)``), so that
    ``q = exp((l - M) / T - log Z)``."""

    logits: torch.Tensor  # (num_race_rows, vocab_shard) fp32
    row_stats: torch.Tensor  # (num_race_rows, 2) fp32: M, log Z


class RaceWork(NamedTuple):
    """A rank's race buffers, allocated once for `race_rows` rows."""

    tile_stats: torch.Tensor  # (num_rows * v_tiles, TILE_STATS) fp32
    counters: torch.Tensor  # (num_draft, row_tiles) int32, 0 between uses
    records: torch.Tensor  # (num_draft, race_rows, REC) fp32
    store: RaceStore
    #: (max_num_seqs,) int32: each draft row's first race row (-1: none),
    #: staged by the host (`DraftQStaging`)
    row_base: torch.Tensor
    #: the most rows a block races (`race_max_rows`, read once by the caller)
    race_rows: int
    #: the records' all-gather takes aiter's custom one (`race_custom_gather`)
    custom_all_gather: bool


def race_custom_gather(tp_group, race_rows: int) -> bool:
    """Whether the race's per-position records cross by aiter's custom
    all-gather: wherever the TP group's custom communicator exists and takes
    a block's records (``race_rows`` rows), whatever
    ``ATOM_USE_CUSTOM_ALL_GATHER`` says; its own switch,
    ``ATOM_SPEC_LOSSLESS_RACE_CUSTOM_GATHER=0``, sends them through RCCL.
    The race pays off only on it: an 8-word record a row, one gather a
    position, and RCCL's gathers cost a DSv4.1 TP8 step on MI355X ~29 us
    more over its 5 positions, most of the selection the race saves. The env
    opts the large gathers out (LM heads, mono rows) where a deployment
    disables them; it is not read here. Without the communicator (multi-node
    TP, a colocated pool it cannot IPC) the race takes RCCL rather than
    assert; so too without a device communicator at all (a simulated TP
    group)."""
    if not envs.ATOM_SPEC_LOSSLESS_RACE_CUSTOM_GATHER:
        return False
    dc = tp_group.device_communicator
    if dc is None:
        return False
    ca = dc.ca_comm
    if ca is None or ca.disabled:
        return False
    records = torch.empty((race_rows, REC), dtype=torch.float32, device="meta")
    return bool(ca.should_custom_ag(records))


def race_work(
    num_draft: int,
    race_rows: int,
    num_race_rows: int,
    vocab_shard: int,
    row_base: torch.Tensor,
    device,
    custom_all_gather: bool = False,
) -> RaceWork:
    """The race's work for blocks of up to ``race_rows`` rows of
    ``num_draft`` positions on a ``vocab_shard``-id shard, its store
    ``num_race_rows`` rows (the race slot map's slots x ``num_draft``)."""
    # the vocab tiles a row are the shard's, the row tiles grow with the rows
    geo = markov_launch_geometry(race_rows, vocab_shard)
    row_tiles = geo.row_tiles
    return RaceWork(
        torch.zeros(
            (race_rows * geo.v_tiles, TILE_STATS), dtype=torch.float32, device=device
        ),
        torch.zeros((num_draft, row_tiles), dtype=torch.int32, device=device),
        torch.zeros((num_draft, race_rows, REC), dtype=torch.float32, device=device),
        RaceStore(
            torch.zeros(
                (num_race_rows, vocab_shard), dtype=torch.float32, device=device
            ),
            torch.zeros((num_race_rows, 2), dtype=torch.float32, device=device),
        ),
        row_base,
        race_rows,
        custom_all_gather,
    )


@triton.jit
def _exp1(r):
    """Exp(1) of a Philox word: U = (r + 1/2) / 2^32, E = -log U, the upper
    half taken as -log1p(-b), b = 1 - U, so E keeps its relative precision
    where it is small (the race's far tail). The race verify's residual
    noise as the host oracle draws it (``race_stages._noise`` is its log2 on
    the device); the draft's is `_race_noise`, whose `_exp_var` is pinned op
    for op to the device
    ``atom.mono.device.race.exp_var(word, bits=32)``."""
    ru = r.to(tl.uint32, bitcast=True)
    hi = ru >= 0x80000000
    v = (
        tl.where(hi, 0xFFFFFFFF - ru, ru).to(tl.float32) + 0.5
    ) * 2.3283064365386963e-10
    e_lo = -tl.log(v)
    e_hi = tl.where(
        v < 0.00390625, v * (1.0 + v * (0.5 + v * 0.3333333333)), -tl.log(1.0 - v)
    )
    return tl.where(hi, e_hi, e_lo)


_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _exp_var(word):
    """``atom.mono.device.race.exp_var(word, bits=32)`` of a Philox word, op
    for op: E = -log2 U (an exponential variable in log2 units), U = (k +
    1/2) 2^-32 for the whole word k, so E spans about 26 nats (as `_exp1`'s does); the upper
    half from x = 1 - U (``~word`` for k), by its series below 2^-5."""
    w = word.to(tl.int32, bitcast=True)
    up = w < 0
    x = (tl.where(up, -1 - w, w).to(tl.float32) + 0.5) * 2.3283064365386963e-10
    lg = -tl.log2(tl.where(up, 1.0 - x, x))
    ser = tl.fma(
        x, tl.fma(x, tl.fma(x, tl.fma(x, 0.2, 0.25), 0.3333333333333333), 0.5), 1.0
    )
    return tl.where(up & (x < 0.03125), x * ser * _LOG2E, lg)


@triton.jit
def _race_noise(seed, offsets):
    """-log2(E) of each id's noise at its int64 counter ``offsets``: E =
    `_exp_var` of ``tl.randint(seed, offsets)``, the first word of
    Philox4x32-10 at the counter's (low, high) words under the sign-extended
    int32 ``seed`` -- the fused draft head's (``draft_head.race_noise``), bit
    for bit. ``E ln 2`` is Exp(1), so
    ``-log E`` is a standard Gumbel up to the constant ``log ln 2``, which no
    race key's order sees."""
    return -tl.log2(_exp_var(tl.randint(seed, offsets)))


@triton.jit
def _race_keys(rel, greedy, seed, offsets):
    """Each id's race key from ``rel = (l - m) / T`` on its tile's max m:
    ``rel - log E`` (``fma(-log2 E, ln 2, rel)``, `_race_noise`), ``rel``
    itself for a greedy row. Its argmax over the tile, moved by ``(m - M) /
    T`` as the tiles and ranks combine, is a draw from ``softmax(l / T)``."""
    return tl.where(greedy[:, None], rel, tl.fma(_race_noise(seed, offsets), _LN2, rel))


@triton.jit
def _row_temperatures(temps_ptr, offs_row, row_mask):
    """Each row's temperature as the race divides by it (1 for a greedy row,
    which races its logits with no noise: the argmax, lowest id first), and
    whether the row is greedy."""
    temps = tl.load(temps_ptr + offs_row, mask=row_mask, other=1.0)
    greedy = temps <= _EPS
    return tl.where(greedy, 1.0, temps), greedy


@triton.jit
def _winner(g_ptr, offs_row, row_mask, num_rows, temps, TP_SIZE: tl.constexpr):
    """Every rank alike, from the ranks' records gathered rank-major in fp32
    memory ``(TP_SIZE * num_rows, REC)``: the winning id, ``l`` at it, the
    row's max ``M`` and ``log Z``. Each rank's best key, relative to its
    shard's max, moves by ``(max - M) / T`` (0 on the rank holding ``M``)
    before the ranks' keys compare."""
    offs_rank = tl.arange(0, TP_SIZE)
    rec = g_ptr + (offs_rank[:, None] * num_rows + offs_row[None, :]) * _REC
    m = row_mask[None, :] & (offs_rank[:, None] < TP_SIZE)
    key = tl.load(rec, mask=m, other=float("-inf"))
    ids = tl.load(rec + 1, mask=m, other=0.0).to(tl.int32, bitcast=True)
    logit = tl.load(rec + 2, mask=m, other=0.0)
    rank_max = tl.load(rec + 3, mask=m, other=float("-inf"))
    rank_z = tl.load(rec + 4, mask=m, other=0.0)
    row_max = tl.max(rank_max, axis=0)
    has = rank_max > float("-inf")
    shift = tl.where(has, (rank_max - row_max[None, :]) / temps[None, :], 0.0)
    log_z = tl.log(tl.sum(tl.where(has, rank_z * tl.exp(shift), 0.0), axis=0))
    packed = tl.where(m & has, pack_max_id(key + shift, ids), EMPTY_K)
    best = tl.max(packed, axis=0)
    l_x = tl.max(tl.where(packed == best[None, :], logit, float("-inf")), axis=0)
    return unpack_id(best), l_x, row_max, log_z


@triton.jit
def _publish(
    idx,
    l_x,
    row_max,
    log_z,
    temps,
    greedy,
    offs_row,
    row_mask,
    out_ptr,
    stride_out,
    q_row_base_ptr,
    race_row_base_ptr,
    position,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    row_stats_ptr,
    stride_q,
):
    """The position's ids into ``out``; for a row with a race row, its
    ``(M, log Z)`` and, where it has a q row too, its one-entry store row
    (the draft, ``q(x)``). A row with a q row but no race row writes no q:
    ``l`` at its draft was never stored, and its verify reads no q either
    (its q slot marked raced, no race slot: `DraftQStaging` stages it the
    -1 q base, the first draft rejected)."""
    tl.store(out_ptr + offs_row * stride_out, idx, mask=row_mask)
    race_base = tl.load(race_row_base_ptr + offs_row, mask=row_mask, other=-1)
    raced = row_mask & (race_base >= 0)
    race_row = (race_base + position).to(tl.int64)
    base = tl.load(q_row_base_ptr + offs_row, mask=row_mask, other=-1)
    live = raced & (base >= 0)
    q_row = (base + position).to(tl.int64)
    q_x = tl.where(greedy, 1.0, tl.exp((l_x - row_max) / temps - log_z))
    tl.store(q_ids_ptr + q_row * stride_q, idx, mask=live)
    tl.store(q_probs_ptr + q_row * stride_q, q_x, mask=live)
    tl.store(q_meta_ptr + q_row * 2, idx * 0 + 1, mask=live)
    tl.store(q_meta_ptr + q_row * 2 + 1, idx * 0, mask=live)
    tl.store(row_stats_ptr + race_row * 2, row_max, mask=raced)
    tl.store(row_stats_ptr + race_row * 2 + 1, log_z, mask=raced)


@triton.jit
def _race_step(
    base_ptr,
    anchor_ptr,
    gathered_ptr,
    w1_ptr,
    w2_ptr,
    out_prev_ptr,
    temps_ptr,
    q_row_base_ptr,
    race_row_base_ptr,
    seed_ptr,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    row_stats_ptr,
    logits_store_ptr,
    tile_stats_ptr,
    counter_ptr,
    record_ptr,
    num_rows,
    vocab_shard,
    vocab_size,
    markov_rank,
    position,
    noise_offset,
    stride_base_row,
    stride_anchor,
    stride_out,
    stride_w1,
    stride_w2,
    stride_q,
    vocab_offset,
    v_tiles,
    FIRST: tl.constexpr,
    TP_SIZE: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    V_TILES_POW2: tl.constexpr,
    LOGITS_GIVEN: tl.constexpr = False,
):
    tile = tl.program_id(0)
    row_tile = tl.program_id(1)
    offs_row = row_tile * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = offs_row < num_rows
    v_mask = offs_v < vocab_shard
    temps, greedy = _row_temperatures(temps_ptr, offs_row, row_mask)
    if FIRST:
        prev = tl.load(anchor_ptr + offs_row * stride_anchor, mask=row_mask, other=0)
    else:
        prev, l_x, row_max, log_z = _winner(
            gathered_ptr, offs_row, row_mask, num_rows, temps, TP_SIZE
        )
        if tile == 0:
            _publish(
                prev,
                l_x,
                row_max,
                log_z,
                temps,
                greedy,
                offs_row,
                row_mask,
                out_prev_ptr,
                stride_out,
                q_row_base_ptr,
                race_row_base_ptr,
                position - 1,
                q_ids_ptr,
                q_probs_ptr,
                q_meta_ptr,
                row_stats_ptr,
                stride_q,
            )
    race_base = tl.load(race_row_base_ptr + offs_row, mask=row_mask, other=-1)
    race_row = (race_base + position).to(tl.int64)
    raced = row_mask & (race_base >= 0)
    logits_at = logits_store_ptr + race_row[:, None] * vocab_shard + offs_v[None, :]
    if LOGITS_GIVEN:
        # `race_check_block`: ``l`` as another draft stored it (0 off a race row)
        vals = tl.load(logits_at, mask=raced[:, None] & v_mask[None, :], other=0.0)
    else:
        vals = markov_logits_tile_of(
            prev,
            base_ptr,
            w1_ptr,
            w2_ptr,
            base_ptr,
            tile,
            offs_row,
            offs_v,
            row_mask,
            v_mask,
            markov_rank,
            stride_base_row,
            stride_w1,
            0,
            stride_w2,
            vocab_offset,
            BLOCK_ROW,
            BLOCK_V,
            BLOCK_K,
            False,
        )
        tl.store(logits_at, vals, mask=raced[:, None] & v_mask[None, :])
    # the tile's race, on its own max: (l - m) / T - log E
    lm = tl.where(v_mask[None, :], vals, float("-inf"))
    tile_max = tl.max(lm, axis=1)
    rel = (lm - tile_max[:, None]) / temps[:, None]
    gid = vocab_offset + offs_v
    seed = tl.load(seed_ptr)
    offsets = (
        noise_offset
        + offs_row[:, None].to(tl.int64) * vocab_size
        + gid[None, :].to(tl.int64)
    )
    key = _race_keys(rel, greedy, seed, offsets)
    key = tl.where(v_mask[None, :], key, float("-inf"))
    tile_key = tl.max(key, axis=1)
    hit = (key == tile_key[:, None]) & v_mask[None, :]
    tile_id = tl.min(tl.where(hit, gid[None, :], _NO_ID), axis=1)
    tile_z = tl.sum(tl.where(v_mask[None, :], tl.exp(rel), 0.0), axis=1)
    ts = tile_stats_ptr + (offs_row * v_tiles + tile) * _TILE_STATS
    tl.store(ts, tile_max, mask=row_mask)
    tl.store(ts + 1, tile_z, mask=row_mask)
    tl.store(ts + 2, tile_key, mask=row_mask)
    tl.store(ts + 3, tile_id.to(tl.float32, bitcast=True), mask=row_mask)
    # the row tile's last program reduces its tiles into this rank's record
    arrived = tl.atomic_add(counter_ptr + row_tile, 1, sem="acq_rel", scope="gpu")
    if arrived == v_tiles - 1:
        offs_t = tl.arange(0, V_TILES_POW2)
        tmask = row_mask[:, None] & (offs_t[None, :] < v_tiles)
        tsp = tile_stats_ptr + (offs_row[:, None] * v_tiles + offs_t[None, :]) * (
            _TILE_STATS
        )
        tm = tl.load(tsp, mask=tmask, other=float("-inf"), cache_modifier=".cg")
        tz = tl.load(tsp + 1, mask=tmask, other=0.0, cache_modifier=".cg")
        tk = tl.load(tsp + 2, mask=tmask, other=float("-inf"), cache_modifier=".cg")
        tid = tl.load(tsp + 3, mask=tmask, other=0.0, cache_modifier=".cg").to(
            tl.int32, bitcast=True
        )
        rank_max = tl.max(tm, axis=1)
        shift = tl.where(tmask, (tm - rank_max[:, None]) / temps[:, None], 0.0)
        rank_z = tl.sum(tl.where(tmask, tz * tl.exp(shift), 0.0), axis=1)
        adjusted = tl.where(tmask, tk + shift, float("-inf"))
        packed = tl.where(tmask, pack_max_id(adjusted, tid), EMPTY_K)
        best = tl.max(packed, axis=1)
        rank_key = tl.max(adjusted, axis=1)
        best_id = unpack_id(best)
        # ``l`` at the best id, as this pass stored it: only a row with race
        # rows has it, and only such a row publishes its q(x) (`_publish`)
        local = tl.where(best == EMPTY_K, 0, best_id - vocab_offset)
        logit_best = tl.load(
            logits_store_ptr + race_row * vocab_shard + local,
            mask=raced,
            other=0.0,
            cache_modifier=".cg",
        )
        rec = record_ptr + offs_row * _REC
        tl.store(rec, rank_key, mask=row_mask)
        tl.store(rec + 1, best_id.to(tl.float32, bitcast=True), mask=row_mask)
        tl.store(rec + 2, logit_best, mask=row_mask)
        tl.store(rec + 3, rank_max, mask=row_mask)
        tl.store(rec + 4, rank_z, mask=row_mask)
        tl.store(counter_ptr + row_tile, 0)


@triton.jit
def _race_last(
    gathered_ptr,
    out_ptr,
    stride_out,
    temps_ptr,
    q_row_base_ptr,
    race_row_base_ptr,
    position,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    row_stats_ptr,
    stride_q,
    num_rows,
    TP_SIZE: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """The last position's winner, one program a ``BLOCK_ROW``-row tile (one
    for a served block, at most `RACE_MAX_ROWS` rows)."""
    offs_row = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < num_rows
    temps, greedy = _row_temperatures(temps_ptr, offs_row, row_mask)
    idx, l_x, row_max, log_z = _winner(
        gathered_ptr, offs_row, row_mask, num_rows, temps, TP_SIZE
    )
    _publish(
        idx,
        l_x,
        row_max,
        log_z,
        temps,
        greedy,
        offs_row,
        row_mask,
        out_ptr,
        stride_out,
        q_row_base_ptr,
        race_row_base_ptr,
        position,
        q_ids_ptr,
        q_probs_ptr,
        q_meta_ptr,
        row_stats_ptr,
        stride_q,
    )


def race_sample_block(
    base_logits: torch.Tensor,  # (num_rows, num_draft, vocab_shard)
    anchor_ids: torch.Tensor,  # (num_rows,)
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,  # (num_rows, num_draft) ids (strided view fine)
    q_store,  # SparseQStore (ids, probs, meta)
    q_row_base: torch.Tensor,  # (>= num_rows,) int32
    temperatures: torch.Tensor,  # (>= num_rows,) fp32
    seed: torch.Tensor,  # (1,) int32
    position_stride: int,
    work: RaceWork,
    vocab_start: int,
    tp_group,
) -> None:
    """The race draft of a ``num_draft``-position block over this rank's
    vocab shard: ``out[:, k]`` drawn from ``softmax(logits_k / T)`` chained
    from ``anchor_ids``; position k's one-entry q row at ``q_row_base + k``
    and its dense q at the race row ``work.row_base + k``. Every rank writes
    the same ids, store rows and ``(M, log Z)``: the ranks' records cross by
    the TP group's all-gather between the launches."""
    num_rows = base_logits.shape[0]
    if num_rows == 0:
        return
    assert (
        num_rows <= work.race_rows
    ), f"{num_rows} rows: races at most {work.race_rows}"
    block = RaceBlock(
        base_logits,
        anchor_ids,
        markov_w1,
        markov_w2,
        out,
        q_store,
        q_row_base,
        temperatures,
        seed,
        position_stride,
        work,
        vocab_start,
        tp_group.world_size,
    )
    gathered = None
    for k in range(block.num_draft):
        rec = block.step(k, gathered)
        gathered = tp_group.all_gather(rec, dim=0, use_custom=work.custom_all_gather)
        if gathered.data_ptr() == rec.data_ptr():
            gathered = gathered.clone()
    block.last(gathered)


class RaceBlock:
    """One rank's launches of a race block: `step` position k (from the
    previous position's gathered records), then `last`; the caller gathers
    each step's records over the ranks in between, rank-major."""

    def __init__(
        self,
        base_logits,
        anchor_ids,
        markov_w1,
        markov_w2,
        out,
        q_store,
        q_row_base,
        temperatures,
        seed,
        position_stride,
        work,
        vocab_start,
        tp_size,
        logits_given=False,
    ):
        self.num_rows, self.num_draft, self.vocab_shard = base_logits.shape
        self.logits_given = logits_given
        self.args = (
            base_logits,
            anchor_ids,
            markov_w1,
            markov_w2,
            out,
            q_store,
            q_row_base,
            temperatures,
            seed,
            position_stride,
            work,
            vocab_start,
        )
        self.tp_size = tp_size
        self.geo = markov_launch_geometry(self.num_rows, self.vocab_shard)
        self.v_tiles_pow2 = triton.next_power_of_2(self.geo.v_tiles)
        self.block_row = min(1024, triton.next_power_of_2(self.num_rows))

    def step(self, k, gathered):
        (
            base_logits,
            anchor_ids,
            markov_w1,
            markov_w2,
            out,
            q_store,
            q_row_base,
            temperatures,
            seed,
            position_stride,
            work,
            vocab_start,
        ) = self.args
        geo, num_rows = self.geo, self.num_rows
        q_ids, q_probs, q_meta = q_store
        base_k = base_logits[:, k]
        rec = work.records[k, :num_rows]
        _race_step[(geo.v_tiles, geo.row_tiles)](
            base_k,
            anchor_ids,
            rec if gathered is None else gathered,
            markov_w1,
            markov_w2,
            out[:, max(k - 1, 0)],
            temperatures,
            q_row_base,
            work.row_base,
            seed,
            q_ids,
            q_probs,
            q_meta,
            work.store.row_stats,
            work.store.logits,
            work.tile_stats,
            work.counters[k],
            rec,
            num_rows,
            self.vocab_shard,
            markov_w2.shape[0],
            markov_w2.shape[1],
            k,
            k * position_stride,
            base_k.stride(0),
            anchor_ids.stride(0),
            out.stride(0),
            markov_w1.stride(0),
            markov_w2.stride(0),
            q_ids.stride(0),
            vocab_start,
            geo.v_tiles,
            FIRST=k == 0,
            TP_SIZE=self.tp_size,
            BLOCK_ROW=geo.block_row,
            BLOCK_V=BLOCK_V,
            BLOCK_K=BLOCK_K,
            V_TILES_POW2=self.v_tiles_pow2,
            LOGITS_GIVEN=self.logits_given,
            num_warps=geo.num_warps,
            num_stages=2,
        )
        return rec

    def last(self, gathered):
        _, _, _, _, out, q_store, q_row_base, temperatures, _, _, work, _ = self.args
        q_ids, q_probs, q_meta = q_store
        _race_last[(triton.cdiv(self.num_rows, self.block_row),)](
            gathered,
            out[:, self.num_draft - 1],
            out.stride(0),
            temperatures,
            q_row_base,
            work.row_base,
            self.num_draft - 1,
            q_ids,
            q_probs,
            q_meta,
            work.store.row_stats,
            q_ids.stride(0),
            self.num_rows,
            TP_SIZE=self.tp_size,
            BLOCK_ROW=self.block_row,
            num_warps=1,
        )


class RaceCheck(NamedTuple):
    """`race_check_block`'s own outputs and tallies, allocated once
    (`race_check_buffers`)."""

    out: torch.Tensor  # (max_num_seqs, num_draft) int32 the reference ids
    q_store: tuple  # (ids, probs, meta) like the draft's SparseQStore
    row_stats: torch.Tensor  # (num_race_rows, 2) fp32 like `RaceStore.row_stats`
    #: (5,) fp32: positions whose id, or q row's id or entry count, is not the
    #: race's; race rows checked; max |M diff|, max |log Z diff|, max |q(x)
    #: diff|
    stats: torch.Tensor


def race_check_buffers(
    work: RaceWork, q_store, max_num_seqs: int, num_draft: int
) -> RaceCheck:
    device = work.store.row_stats.device
    return RaceCheck(
        torch.zeros((max_num_seqs, num_draft), dtype=torch.int32, device=device),
        tuple(torch.zeros_like(t) for t in q_store),
        torch.zeros_like(work.store.row_stats),
        torch.zeros(5, dtype=torch.float32, device=device),
    )


def race_check_block(
    ids: torch.Tensor,  # (num_rows, num_draft) the draft's ids
    anchor_ids: torch.Tensor,  # (num_rows,)
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    q_store,
    q_row_base: torch.Tensor,  # (num_rows,) int32
    temperatures: torch.Tensor,
    seed: torch.Tensor,
    position_stride: int,
    work: RaceWork,
    check: RaceCheck,
    vocab_start: int,
    tp_group,
) -> None:
    """A debug check of a draft that stored its Markov logits ``l`` at its
    race rows of ``work.store`` (a fused draft head's race): the race
    of `race_sample_block` on those logits (``LOGITS_GIVEN``), its ids, q rows
    and ``(M, log Z)`` into ``check``'s buffers, tallied against the draft's
    at the race rows (``check.stats``). Given the same logits and seed the two
    draw the same ids bit for bit; ``M`` is the same max, ``log Z`` and
    ``q(x)`` agree to fp32 rounding (their sums run in another order)."""
    num_rows, num_draft = ids.shape
    if num_rows == 0:
        return
    assert (
        num_rows <= work.race_rows
    ), f"{num_rows} rows: races at most {work.race_rows}"
    assert (
        num_rows <= check.out.shape[0] and num_draft <= check.out.shape[1]
    ), f"{num_rows} x {num_draft} ids: the check holds {tuple(check.out.shape)}"
    vocab_shard = work.store.logits.shape[1]
    tp_size = 1 if tp_group is None else tp_group.world_size
    shell = work.store.logits.new_zeros(1).expand(num_rows, num_draft, vocab_shard)
    out = check.out[:num_rows, :num_draft]
    block = RaceBlock(
        shell,
        anchor_ids,
        markov_w1,
        markov_w2,
        out,
        check.q_store,
        q_row_base,
        temperatures,
        seed,
        position_stride,
        work._replace(store=RaceStore(work.store.logits, check.row_stats)),
        vocab_start,
        tp_size,
        logits_given=True,
    )
    gathered = None
    for k in range(num_draft):
        rec = block.step(k, gathered)
        if tp_group is None:
            gathered = rec.clone()
        else:
            gathered = tp_group.all_gather(
                rec, dim=0, use_custom=work.custom_all_gather
            )
            if gathered.data_ptr() == rec.data_ptr():
                gathered = gathered.clone()
    block.last(gathered)
    positions = torch.arange(num_draft, device=ids.device)
    race_base = work.row_base[:num_rows]
    raced = (race_base >= 0)[:, None].expand(num_rows, num_draft)
    has_q = raced & (q_row_base[:num_rows] >= 0)[:, None]
    race_rows = (race_base[:, None] + positions).clamp(min=0).long()
    q_rows = (q_row_base[:num_rows, None] + positions).clamp(min=0).long()
    # a q row as the verify reads it: its id and its entry count too
    q_ids, q_meta = (check.q_store[k][q_rows] != q_store[k][q_rows] for k in (0, 2))
    q_miss = (q_ids[..., 0] | q_meta[..., 0]) & has_q
    miss = (((out != ids.to(out.dtype)) & raced) | q_miss).sum().float()
    d_stats = (check.row_stats[race_rows] - work.store.row_stats[race_rows]).abs()
    d_stats = torch.where(raced[..., None], d_stats, 0.0)
    dq = (check.q_store[1][q_rows, 0] - q_store[1][q_rows, 0]).abs()
    dq = torch.where(has_q, dq, 0.0)
    s = check.stats
    s[0] += miss
    s[1] += raced.sum().float()
    s[2] = torch.maximum(s[2], d_stats[..., 0].max())
    s[3] = torch.maximum(s[3], d_stats[..., 1].max())
    s[4] = torch.maximum(s[4], dq.max())
