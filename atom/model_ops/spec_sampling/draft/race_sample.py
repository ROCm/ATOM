# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race draft: a lossless DSpark Markov block sampled with no selection.

On by default under ``ATOM_SPEC_LOSSLESS_SAMPLING`` on gfx950 (`RACE_ARCHS`)
wherever the draft keeps its LM head TP-sharded (`race_enabled`; ``ATOM_SPEC_LOSSLESS_RACE=0`` keeps
`dspark_markov_sample`'s top-n q, which also drafts every block the race
does not take). Only batches up to `race_max_rows` rows race: past it the dense ``s`` it writes and the verify reads costs more than
the selection it saves, and the block takes the top-n draft, its rows marked
so (`race_mark_rows`) -- each q row's ``RaceStore.raced`` says which draft
wrote it, and the verify re-decides only the raced requests.

q is ``softmax(s)`` over the WHOLE vocab, ``s = logits / T`` -- no reach cut,
no top-n, no top-k / top-p on the draft side (the verify still filters the
target: p_f is `Sampler`'s) -- and a token is drawn by the exponential race
``x = argmax_v (s_v log2(e) - log2 E_v)``, ``E_v`` an exponential variable
(`_race_noise`: Philox4x32 at the counter of (seed, position, row, global
id)), which is a draw from ``softmax(s)``; the fused V4.1 draft head
(``deepseek_v41/mono/kernels/draft_head``, ``race``) draws the same ids from
the same s. Each TP rank races its
own vocab shard; the ranks then exchange one record a row (their best packed
``(key, id)``, ``s`` there, and their shard's ``(max s, sum exp(s - max))``),
from which every rank alike takes the winner, ``lse = log sum exp s`` and
``q(x) = exp(s_x - lse)``. No rank ever holds a q row: the verify reads ``s``
back (`RaceStore.logits`, this rank's shard, by q row) with ``lse``.

Per position one launch (`_race_step`): the previous position's winner from
the ranks' records, the Markov GEMV, ``s`` stored, each tile's race best
folded by ``atomic_max`` and its ``(max, sum exp)``; the tiles' last program
of a row tile reduces them into the rank's record, which the ranks
all-gather (one small all-gather a position, aiter's custom one wherever the
TP group has it, `race_custom_gather`) before the next launch.
One closing launch (`_race_last`) takes the last position's winner. Each
position's q row in the `SparseQStore` is
one entry, the draft (id, q(x)), so the verify's renorm and accept tests read
it as they read any store; only the residual and the block rule's masses need
the dense q (`race_verify`).

CUDA-graph safe: seed, temperatures and q row bases are device memory, the
grid comes from static shapes, counters and packed words reset in the launch
that consumes them.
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
from atom.model_ops.packed_argmax import EMPTY, EMPTY_K, pack_max_id
from atom.sampling_params import SAMPLER_EPS
from atom.utils import envs

#: Words of a rank's record a row: packed (key, id) lo / hi, s at its id,
#: the shard's max s, its sum exp(s - max); padded to 8.
REC = 8
_REC = tl.constexpr(REC)
_EPS = tl.constexpr(SAMPLER_EPS)


#: The most rows a block races on the `RACE_REF_SHARD`-id vocab shard it was
#: measured on (``ATOM_SPEC_LOSSLESS_RACE_MAX_BS`` overrides).
#: TP8 DSv4.1 on MI355X, draft + verify GPU time a step, top-n vs race (us):
#: 1 row 173 / 124, 8 rows 178 / 146, 16 rows 192 / 173, 24 rows 200 / 251,
#: 64 rows 228 / 385 -- past 16 rows the race's launch tiles grow and its dense
#: s (written, then read by the verify) outweighs the selection it saves.
RACE_MAX_ROWS = 16
#: The vocab shard `RACE_MAX_ROWS` was measured on: DSv4.1's 129280 ids at TP8.
RACE_REF_SHARD = 16160

#: The GPUs the race draft was validated on (served correctness and timing,
#: MI355X). Its kernels are no arch-specific code, but its verify spins on
#: system-scope flags in a peer buffer no other GPU has run; elsewhere the
#: top-n draft runs (`DSparkLossless.race_unsupported_reason`).
RACE_ARCHS = ("gfx950",)


def race_enabled() -> bool:
    return envs.ATOM_SPEC_LOSSLESS_RACE


def race_max_rows(vocab_shard: int) -> int:
    """The most rows a block races on a ``vocab_shard``-id shard:
    ``ATOM_SPEC_LOSSLESS_RACE_MAX_BS`` where set, else `RACE_MAX_ROWS` scaled
    by the shard's width, so a block's dense s (``rows x vocab_shard``
    written, then read by the verify) never exceeds the size the crossover
    was measured at: 16 rows at TP8, 8 at TP4, 4 at TP2 on DSv4.1, never
    more than 16 on a narrower shard. A bound only: every request is
    verified by the draft that drew it, so it moves speed, not the
    distribution."""
    rows = envs.ATOM_SPEC_LOSSLESS_RACE_MAX_BS
    if rows is not None:
        return rows
    return max(1, min(RACE_MAX_ROWS, RACE_MAX_ROWS * RACE_REF_SHARD // vocab_shard))


class RaceStore(NamedTuple):
    """The dense draft q the race verify reads, by q row: this rank's shard
    of ``s = logits / T``, the whole row's ``lse``, and whether the race
    drafted the row (else the top-n draft did, its q in the store alone)."""

    logits: torch.Tensor  # [q rows, V / tp] fp32
    lse: torch.Tensor  # [q rows] fp32
    raced: torch.Tensor  # [q rows] int32


class RaceWork(NamedTuple):
    """A rank's race buffers, allocated once for the max batch."""

    packed: torch.Tensor  # [T, max_rows] int64, EMPTY between uses
    tile_stats: torch.Tensor  # [max_rows, v_tiles, 2] fp32
    counters: torch.Tensor  # [T, max_row_tiles] int32, 0 between uses
    records: torch.Tensor  # [T, max_rows, REC] fp32
    store: RaceStore
    #: the most rows a block races (`race_max_rows`, read once here)
    race_rows: int
    #: the records' all-gather takes aiter's custom one (`race_custom_gather`)
    custom_all_gather: bool


def race_custom_gather(tp_group, race_rows: int) -> bool:
    """Whether the race's per-position records cross by aiter's custom
    all-gather: wherever the TP group's custom communicator exists and takes
    a block's records, whatever ``ATOM_USE_CUSTOM_ALL_GATHER`` says; its own
    switch, ``ATOM_SPEC_LOSSLESS_RACE_CUSTOM_GATHER=0``, sends them through
    RCCL. The race
    pays off only on it: 5 words a row, one gather a position, and RCCL's
    gathers cost a DSv4.1 TP8 step on MI355X ~29 us more over its 5
    positions, most of the selection the race saves (c1 ITL: 0.7043 ms on
    the custom gather, 0.7128 on RCCL, 0.7162-0.7184 for the top-n draft).
    The env opts the large gathers out (LM heads, mono rows) where a
    deployment disables them; it is not read here. Without the communicator
    (multi-node TP, a colocated pool it cannot IPC) the race takes RCCL
    rather than assert; so too without a device communicator at all
    (a simulated TP group)."""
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
    num_draft, max_rows, q_rows, vocab_shard, device, custom_all_gather=False
) -> RaceWork:
    geo = markov_launch_geometry(max_rows, vocab_shard)
    max_row_tiles = max(
        markov_launch_geometry(n, vocab_shard).row_tiles for n in range(1, max_rows + 1)
    )
    return RaceWork(
        torch.full((num_draft, max_rows), EMPTY, dtype=torch.int64, device=device),
        torch.zeros((max_rows, geo.v_tiles, 2), dtype=torch.float32, device=device),
        torch.zeros((num_draft, max_row_tiles), dtype=torch.int32, device=device),
        torch.zeros((num_draft, max_rows, REC), dtype=torch.float32, device=device),
        RaceStore(
            torch.zeros((q_rows, vocab_shard), dtype=torch.float32, device=device),
            torch.zeros((q_rows,), dtype=torch.float32, device=device),
            torch.zeros((q_rows,), dtype=torch.int32, device=device),
        ),
        race_max_rows(vocab_shard),
        custom_all_gather,
    )


@triton.jit
def _exp1(r):
    """Exp(1) of a Philox word: U = (r + 1/2) / 2^32, E = -log U, the upper
    half taken as -log1p(-b), b = 1 - U, so E keeps its relative precision
    where it is small (the race's far tail). The ratio verify's noise
    (``race_verify``); the draft's is `_race_noise`."""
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


@triton.jit
def _exp_var(word):
    """``atom.mono.device.race.exp_var`` of a Philox word, op for op: E =
    -log2 U (an exponential variable in log2 units), U = (k + 1/2) 2^-24 for
    the word's top 24 bits k; the upper half from x = 1 - U (exact), by its
    series below 2^-5."""
    kk = ((word >> 8) & 0xFFFFFF).to(tl.int32)
    up = kk >= (1 << 23)
    x = (tl.where(up, 0xFFFFFF - kk, kk).to(tl.float32) + 0.5) * 5.9604644775390625e-08
    lg = -tl.log2(tl.where(up, 1.0 - x, x))
    ser = tl.fma(
        x, tl.fma(x, tl.fma(x, tl.fma(x, 0.2, 0.25), 0.3333333333333333), 0.5), 1.0
    )
    return tl.where(up & (x < 0.03125), x * ser * _LOG2E, lg)


@triton.jit
def _race_noise(seed, offsets):
    """-log2(E) of each id's noise at its int64 counter ``offsets``: E =
    `_exp_var` of the first word of Philox4x32-10 at the counter's (low,
    high) words under the sign-extended int32 ``seed`` -- the fused draft
    head's (``draft_head.race_key``), bit for bit."""
    lo = (offsets & 0xFFFFFFFF).to(tl.uint32)
    hi = ((offsets >> 32) & 0xFFFFFFFF).to(tl.uint32)
    zero = lo * 0
    word, _, _, _ = tl.philox(seed, lo, hi, zero, zero)
    return -tl.log2(_exp_var(word))


@triton.jit
def _race_keys(s, greedy, seed, offsets):
    """Each id's race key: ``s`` log2(e) - log2(E) (`_race_noise`), ``s``
    itself for a greedy row. Its argmax is a draw from softmax(s)."""
    return tl.where(greedy[:, None], s, tl.fma(s, _LOG2E, _race_noise(seed, offsets)))


@triton.jit
def _gathered_words(g_ptr, offs_row, row_mask, num_rows, W: tl.constexpr):
    """The W ranks' records of each row from gathered fp32 memory
    ``[W * num_rows, REC]``, as int32 words ``[W, rows]`` x 5."""
    offs_w = tl.arange(0, W)
    base = g_ptr + (offs_w[:, None] * num_rows + offs_row[None, :]) * _REC
    m = row_mask[None, :] & (offs_w[:, None] < W)
    w0 = tl.load(base, mask=m, other=0.0).to(tl.int32, bitcast=True)
    w1 = tl.load(base + 1, mask=m, other=0.0).to(tl.int32, bitcast=True)
    w2 = tl.load(base + 2, mask=m, other=0.0).to(tl.int32, bitcast=True)
    w3 = tl.load(base + 3, mask=m, other=0.0).to(tl.int32, bitcast=True)
    w4 = tl.load(base + 4, mask=m, other=0.0).to(tl.int32, bitcast=True)
    return w0, w1, w2, w3, w4


@triton.jit
def _winner(w0, w1, w2, w3, w4, row_mask):
    """Every rank alike, from the ranks' record words ``[W, rows]``: (id, s
    at it, lse)."""
    packed = (w1.to(tl.int64) << 32) | (w0.to(tl.int64) & 0xFFFFFFFF)
    packed = tl.where(row_mask[None, :], packed, EMPTY_K)
    best = tl.max(packed, axis=0)
    s = w2.to(tl.float32, bitcast=True)
    m = w3.to(tl.float32, bitcast=True)
    z = w4.to(tl.float32, bitcast=True)
    s_x = tl.max(tl.where(packed == best[None, :], s, float("-inf")), axis=0)
    ms = tl.max(m, axis=0)
    total = tl.sum(
        tl.where(m > float("-inf"), z * tl.exp(m - ms[None, :]), 0.0), axis=0
    )
    lse = ms + tl.log(total)
    idx = (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32)
    idx = tl.where(best == EMPTY_K, 0, idx)
    return idx, s_x, lse


@triton.jit
def _publish(
    idx,
    s_x,
    lse,
    offs_row,
    row_mask,
    out_ptr,
    stride_out,
    temps_ptr,
    q_row_base_ptr,
    position,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    lse_out_ptr,
    raced_ptr,
    stride_q,
):
    """The position's ids into ``out`` and, for a live q row, its one-entry
    store row (the draft, q(x)) and its lse."""
    tl.store(out_ptr + offs_row * stride_out, idx, mask=row_mask)
    base = tl.load(q_row_base_ptr + offs_row, mask=row_mask, other=-1)
    live = row_mask & (base >= 0)
    q_row = (base + position).to(tl.int64)
    temps = tl.load(temps_ptr + offs_row, mask=row_mask, other=1.0)
    greedy = temps <= _EPS
    q_x = tl.where(greedy, 1.0, tl.exp(s_x - lse))
    tl.store(q_ids_ptr + q_row * stride_q, idx, mask=live)
    tl.store(q_probs_ptr + q_row * stride_q, q_x, mask=live)
    tl.store(q_meta_ptr + q_row * 2, idx * 0 + 1, mask=live)
    tl.store(q_meta_ptr + q_row * 2 + 1, idx * 0, mask=live)
    tl.store(lse_out_ptr + q_row, tl.where(greedy, 0.0, lse), mask=live)
    tl.store(raced_ptr + q_row, idx * 0 + 1, mask=live)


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
    seed_ptr,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    lse_ptr,
    raced_ptr,
    s_store_ptr,
    packed_ptr,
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
    W: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    VT: tl.constexpr,
    S_GIVEN: tl.constexpr = False,
):
    tile = tl.program_id(0)
    row_tile = tl.program_id(1)
    offs_row = row_tile * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = offs_row < num_rows
    v_mask = offs_v < vocab_shard
    if FIRST:
        prev = tl.load(anchor_ptr + offs_row * stride_anchor, mask=row_mask, other=0)
    else:
        w0, w1, w2, w3, w4 = _gathered_words(
            gathered_ptr, offs_row, row_mask, num_rows, W
        )
        prev, s_x, lse = _winner(w0, w1, w2, w3, w4, row_mask)
        if tile == 0:
            _publish(
                prev,
                s_x,
                lse,
                offs_row,
                row_mask,
                out_prev_ptr,
                stride_out,
                temps_ptr,
                q_row_base_ptr,
                position - 1,
                q_ids_ptr,
                q_probs_ptr,
                q_meta_ptr,
                lse_ptr,
                raced_ptr,
                stride_q,
            )
    temps = tl.load(temps_ptr + offs_row, mask=row_mask, other=1.0)
    greedy = temps <= _EPS
    base = tl.load(q_row_base_ptr + offs_row, mask=row_mask, other=-1)
    q_row = (base + position).to(tl.int64)
    live = row_mask & (base >= 0)
    s_at = s_store_ptr + q_row[:, None] * vocab_shard + offs_v[None, :]
    if S_GIVEN:
        # `race_check_block`: s as another draft stored it (0 off a q row)
        s = tl.load(s_at, mask=live[:, None] & v_mask[None, :], other=0.0)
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
        s = vals / tl.where(greedy, 1.0, temps)[:, None]
        tl.store(s_at, s, mask=live[:, None] & v_mask[None, :])
    gid = vocab_offset + offs_v
    seed = tl.load(seed_ptr)
    offsets = (
        noise_offset
        + offs_row[:, None].to(tl.int64) * vocab_size
        + gid[None, :].to(tl.int64)
    )
    key = _race_keys(s, greedy, seed, offsets)
    key = tl.where(v_mask[None, :], key, float("-inf"))
    kmax = tl.max(key, axis=1)
    hit = (key == kmax[:, None]) & v_mask[None, :]
    kid = tl.min(tl.where(hit, gid[None, :], 2147483647), axis=1)
    packed = pack_max_id(kmax, kid)
    tl.atomic_max(
        packed_ptr + offs_row,
        packed,
        mask=row_mask & (kid != 2147483647),
        sem="relaxed",
    )
    sm = tl.where(v_mask[None, :], s, float("-inf"))
    tmax = tl.max(sm, axis=1)
    tz = tl.sum(tl.where(v_mask[None, :], tl.exp(sm - tmax[:, None]), 0.0), axis=1)
    ts = tile_stats_ptr + (offs_row * v_tiles + tile) * 2
    tl.store(ts, tmax, mask=row_mask)
    tl.store(ts + 1, tz, mask=row_mask)
    # the row tile's last program reduces its rows into this rank's record
    arrived = tl.atomic_add(counter_ptr + row_tile, 1, sem="acq_rel", scope="gpu")
    if arrived == v_tiles - 1:
        best = tl.atomic_xchg(
            packed_ptr + offs_row,
            tl.full([BLOCK_ROW], EMPTY_K, tl.int64),
            mask=row_mask,
            sem="acquire",
            scope="gpu",
        )
        best = tl.where(row_mask, best, EMPTY_K)
        bid = (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32)
        local = tl.where(best == EMPTY_K, 0, bid - vocab_offset)
        s_best = tl.load(
            s_store_ptr + q_row * vocab_shard + local,
            mask=live,
            other=0.0,
            cache_modifier=".cg",
        )
        offs_t = tl.arange(0, VT)
        tmask = row_mask[:, None] & (offs_t[None, :] < v_tiles)
        tsp = tile_stats_ptr + (offs_row[:, None] * v_tiles + offs_t[None, :]) * 2
        tm = tl.load(tsp, mask=tmask, other=float("-inf"), cache_modifier=".cg")
        tzs = tl.load(tsp + 1, mask=tmask, other=0.0, cache_modifier=".cg")
        m_r = tl.max(tm, axis=1)
        z_r = tl.sum(
            tl.where(tm > float("-inf"), tzs * tl.exp(tm - m_r[:, None]), 0.0), axis=1
        )
        rec = record_ptr + offs_row * _REC
        tl.store(
            rec,
            (best & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True),
            mask=row_mask,
        )
        tl.store(
            rec + 1,
            (best >> 32).to(tl.int32).to(tl.float32, bitcast=True),
            mask=row_mask,
        )
        tl.store(rec + 2, s_best, mask=row_mask)
        tl.store(rec + 3, m_r, mask=row_mask)
        tl.store(rec + 4, z_r, mask=row_mask)
        tl.store(counter_ptr + row_tile, 0)


@triton.jit
def _race_last(
    gathered_ptr,
    out_ptr,
    stride_out,
    temps_ptr,
    q_row_base_ptr,
    position,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    lse_ptr,
    raced_ptr,
    stride_q,
    num_rows,
    W: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """The last position's winner."""
    offs_row = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < num_rows
    w0, w1, w2, w3, w4 = _gathered_words(gathered_ptr, offs_row, row_mask, num_rows, W)
    idx, s_x, lse = _winner(w0, w1, w2, w3, w4, row_mask)
    _publish(
        idx,
        s_x,
        lse,
        offs_row,
        row_mask,
        out_ptr,
        stride_out,
        temps_ptr,
        q_row_base_ptr,
        position,
        q_ids_ptr,
        q_probs_ptr,
        q_meta_ptr,
        lse_ptr,
        raced_ptr,
        stride_q,
    )


def race_sample_block(
    base_logits: torch.Tensor,  # [B, T, V / tp]
    anchor_ids: torch.Tensor,  # [B]
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,  # [B, T] ids (strided view fine)
    q_store,  # SparseQStore (ids, probs, meta)
    q_row_base: torch.Tensor,  # [>= B] int32
    temperatures: torch.Tensor,  # [>= B] fp32
    seed: torch.Tensor,  # [1] int32
    position_stride: int,
    work: RaceWork,
    vocab_start: int,
    tp_group,
) -> None:
    """The race draft of a ``T``-position block over this rank's vocab shard
    (the whole vocab where ``tp_group`` is None): ``out[:, k]`` drawn from
    ``softmax(logits_k / T)`` chained from ``anchor_ids``; position k's
    one-entry q row at ``q_row_base + k`` and its dense q in ``work.store``.
    Every rank writes the same ids, store rows and lse: the ranks'
    records cross by an all-gather between the launches."""
    if base_logits.shape[0] == 0:
        return
    world = 1 if tp_group is None else tp_group.world_size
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
        world,
    )
    gathered = None
    for k in range(block.num_draft):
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


class RaceBlock:
    """One rank's launches of a race block: `step` position k (from the
    previous position's records), then `last`; the caller gathers each
    step's records over the ranks in between."""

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
        world,
        s_given=False,
    ):
        self.num_rows, self.num_draft, self.v_local = base_logits.shape
        self.s_given = s_given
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
        self.world = world
        self.geo = markov_launch_geometry(self.num_rows, self.v_local)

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
            seed,
            q_ids,
            q_probs,
            q_meta,
            work.store.lse,
            work.store.raced,
            work.store.logits,
            work.packed[k],
            work.tile_stats,
            work.counters[k],
            rec,
            num_rows,
            self.v_local,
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
            W=self.world,
            BLOCK_ROW=geo.block_row,
            BLOCK_V=BLOCK_V,
            BLOCK_K=BLOCK_K,
            VT=triton.next_power_of_2(geo.v_tiles),
            S_GIVEN=self.s_given,
            num_warps=geo.num_warps,
            num_stages=2,
        )
        return rec

    def last(self, gathered):
        _, _, _, _, out, q_store, q_row_base, temperatures, _, _, work, _ = self.args
        q_ids, q_probs, q_meta = q_store
        block_row = min(1024, triton.next_power_of_2(self.num_rows))
        _race_last[(triton.cdiv(self.num_rows, block_row),)](
            work.records if gathered is None else gathered,
            out[:, self.num_draft - 1],
            out.stride(0),
            temperatures,
            q_row_base,
            self.num_draft - 1,
            q_ids,
            q_probs,
            q_meta,
            work.store.lse,
            work.store.raced,
            q_ids.stride(0),
            self.num_rows,
            W=self.world,
            BLOCK_ROW=block_row,
            num_warps=1,
        )


@triton.jit
def _unmark(raced_ptr, q_row_base_ptr, num_rows, num_draft, BLOCK_ROW: tl.constexpr):
    offs_row = tl.arange(0, BLOCK_ROW)
    base = tl.load(q_row_base_ptr + offs_row, mask=offs_row < num_rows, other=-1)
    live = base >= 0
    for k in range(num_draft):
        tl.store(raced_ptr + base + k, base * 0, mask=live)


def race_mark_rows(work: RaceWork, q_row_base: torch.Tensor, num_draft: int) -> None:
    """The rows of a block the top-n draft writes (``q_row_base``'s, ``num_draft``
    positions each): not raced, so the verify keeps their chain verdict."""
    num_rows = q_row_base.shape[0]
    if num_rows == 0:
        return
    _unmark[(1,)](
        work.store.raced,
        q_row_base,
        num_rows,
        num_draft,
        BLOCK_ROW=triton.next_power_of_2(num_rows),
        num_warps=4,
    )


class RaceCheck(NamedTuple):
    """`race_check_block`'s own outputs and tallies, allocated once
    (`race_check_buffers`)."""

    out: torch.Tensor  # [max_rows, T] int32 the reference ids
    q_store: tuple  # (ids, probs, meta) like the draft's SparseQStore
    lse: torch.Tensor  # [q rows] fp32
    raced: torch.Tensor  # [q rows] int32
    #: [4] fp32: id mismatches, rows checked, max |lse diff|, max |q(x) diff|
    stats: torch.Tensor


def race_check_buffers(work: RaceWork, q_store, max_rows, num_draft) -> RaceCheck:
    device = work.store.lse.device
    return RaceCheck(
        torch.zeros((max_rows, num_draft), dtype=torch.int32, device=device),
        tuple(torch.zeros_like(t) for t in q_store),
        torch.zeros_like(work.store.lse),
        torch.zeros_like(work.store.raced),
        torch.zeros(4, dtype=torch.float32, device=device),
    )


def race_check_block(
    ids: torch.Tensor,  # [B, T] the draft's ids
    anchor_ids: torch.Tensor,  # [B]
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    q_store,
    q_row_base: torch.Tensor,  # [B] int32
    temperatures: torch.Tensor,
    seed: torch.Tensor,
    position_stride: int,
    work: RaceWork,
    check: RaceCheck,
    vocab_start: int,
    tp_group,
) -> None:
    """A debug check of a draft that stored its ``s`` in ``work.store``
    (the fused V4.1 draft head's race): the race of `race_sample_block` on
    that ``s`` (``S_GIVEN``), its ids, q rows and lse into ``check``'s
    buffers, tallied against the draft's (``check.stats``, live rows only).
    Given the same s the two draw the same ids bit for bit."""
    bs, num_draft = ids.shape
    if bs == 0:
        return
    v_local = work.store.logits.shape[1]
    world = 1 if tp_group is None else tp_group.world_size
    shell = work.store.logits.new_zeros(1).expand(bs, num_draft, v_local)
    store = RaceStore(work.store.logits, check.lse, check.raced)
    out = check.out[:bs]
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
        work._replace(store=store),
        vocab_start,
        world,
        s_given=True,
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
    live = (q_row_base[:bs] >= 0)[:, None].expand(bs, num_draft)
    rows = (q_row_base[:bs, None] + torch.arange(num_draft, device=ids.device)).clamp(
        min=0
    )
    rows = rows.long()
    miss = ((out != ids.to(out.dtype)) & live).sum().float()
    dlse = torch.where(live, (check.lse[rows] - work.store.lse[rows]).abs(), 0.0)
    dq = torch.where(live, (check.q_store[1][rows, 0] - q_store[1][rows, 0]).abs(), 0.0)
    s = check.stats
    s[0] += miss
    s[1] += live.sum().float()
    s[2] = torch.maximum(s[2], dlse.max())
    s[3] = torch.maximum(s[3], dq.max())
