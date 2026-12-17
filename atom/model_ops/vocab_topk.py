# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM-owned TP vocabulary-shard merge for ``ParallelLMHead``.

A key orders exactly like (logit descending, global token id ascending), so
one ``tl.topk`` does a selection with ``tie="low"`` and an exact order, and
the merge of every rank's candidates is another ``tl.topk`` over the same key
space, whatever order they arrive in. Logits are read straight from the bf16
GEMM output. Ranks exchange ``(logit, id)`` fp32 pairs, the id bit-cast from
int32, so the collective moves real floats and small denormals only.

This implements ATOM's rank-major collective ABI and deterministic token-id
tie break; it is orchestration around ATOM's sharded LM head rather than a
model-independent AIter operator.
"""

import torch
import triton
import triton.language as tl

_ID_BITS = tl.constexpr(24)
_ID_MASK = tl.constexpr((1 << 24) - 1)
# Above the 32-bit ordered logit at bits 24..55: every real candidate
# outranks the zero that masked-off and padding lanes carry.
_REAL = tl.constexpr(1 << 60)
MAX_VOCAB = 1 << 24
# Logits one program selects from; at most 1 << 14, which with a bf16 logit's
# 16 bits and the real bit fills an int32 key.
TILE = 2048
# Fixed gfx950 defaults for the admitted K=16/32 path. Tile selection and TP
# merge are named separately because their candidate widths differ and future
# offline sweeps must be able to tune them independently. Runtime autotune is
# avoided in this graph-preparation path; these defaults are not claimed optimal.
_TILE_TOPK_NUM_WARPS = 4
_MERGE_TOPK_NUM_WARPS = 4

_OUT_IDS = 0  # ids int64 and logits fp32, two [rows, K]
_OUT_PAIRS = 1  # [rows, K, 2] fp32 (logit, id bits)


def _cpu_topk(values: torch.Tensor, ids: torch.Tensor, top_k: int):
    """Reference ordering for the CPU lane: non-NaN logit descending, then
    global id ascending; NaNs sort strictly below ``-inf``."""
    order = torch.argsort(ids.expand_as(values), dim=-1, stable=True)
    values = values.float()
    values = torch.where(values == 0, values.new_zeros(()), values)
    values = torch.gather(values, -1, order)
    ids = torch.gather(ids.expand_as(values), -1, order)
    nan = torch.isnan(values)
    by_value = torch.argsort(
        values.masked_fill(nan, -torch.inf), dim=-1, descending=True, stable=True
    )
    values, ids, nan = (torch.gather(t, -1, by_value) for t in (values, ids, nan))
    by_nan = torch.argsort(nan.to(torch.int8), dim=-1, stable=True)
    return (
        torch.gather(ids, -1, by_nan)[..., :top_k],
        torch.gather(values, -1, by_nan)[..., :top_k],
    )


@triton.jit
def _vocab_key(x, gid, valid):
    """One int64 that orders like (x descending, gid ascending); 0 if not
    ``valid``. NaN ranks below -inf; -0.0 is 0.0."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, 0, bits)
    ordered = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000)
    ordered = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0, ordered)
    key = _REAL | (ordered.to(tl.int64) << _ID_BITS) | (_ID_MASK - gid).to(tl.int64)
    return tl.where(valid, key, 0)


@triton.jit
def _key_logit_id(key):
    ordered = ((key >> _ID_BITS) & 0xFFFFFFFF).to(tl.uint32)
    bits = ordered ^ tl.where(ordered >> 31 != 0, 0x80000000, 0xFFFFFFFF)
    return bits.to(tl.float32, bitcast=True), _ID_MASK - (key & _ID_MASK)


@triton.jit
def _tile_topk_kernel(
    logits,
    row_stride,
    width,
    vocab_start,
    num_embeddings,
    keys,
    TILE: tl.constexpr,
    LOCAL_BITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BF16: tl.constexpr,
):
    """One (row, tile) of the local logits down to its top BLOCK_T keys.

    A bf16 tile selects on int32 keys -- its 16 bits ordered, above the
    offset in the tile, both inverted where the int64 key inverts them --
    which halves the selection's work; the winners are widened after."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    local = tl.arange(0, TILE)
    off = tile * TILE + local
    gid = vocab_start + off
    valid = (off < width) & (gid < num_embeddings)
    ptr = logits + row.to(tl.int64) * row_stride + off
    if BF16:
        bits = tl.load(ptr, mask=off < width, other=0.0).to(tl.uint16, bitcast=True)
        bits = tl.where(bits == 0x8000, 0, bits).to(tl.uint32)
        ordered = bits ^ tl.where(bits >> 15 != 0, 0xFFFF, 0x8000)
        ordered = tl.where((bits & 0x7FFF) > 0x7F80, 0, ordered)
        key = (1 << (16 + LOCAL_BITS)) | (ordered << LOCAL_BITS) | (TILE - 1 - local)
        key = tl.where(valid, key.to(tl.int32), 0)
        winners = tl.topk(key, BLOCK_T)
        ordered = ((winners >> LOCAL_BITS) & 0xFFFF).to(tl.uint32)
        bits = ordered ^ tl.where(ordered >> 15 != 0, 0x8000, 0xFFFF)
        x = (bits << 16).to(tl.float32, bitcast=True)
        gid = vocab_start + tile * TILE + (TILE - 1) - (winners & (TILE - 1))
        winners = _vocab_key(x, gid, winners != 0)
    else:
        x = tl.load(ptr, mask=off < width, other=0.0).to(tl.float32)
        winners = tl.topk(_vocab_key(x, gid, valid), BLOCK_T)
    t = tl.arange(0, BLOCK_T)
    tl.store(keys + (row * tl.num_programs(1) + tile) * BLOCK_T + t, winners)


@triton.jit(do_not_specialize=["src_stride"])
def _merge_topk_kernel(
    src,
    src_stride,
    row_stride,
    out_a,
    out_b,
    K: tl.constexpr,
    PER_SRC: tl.constexpr,
    REAL: tl.constexpr,
    CANDIDATES: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SRC_PAIRS: tl.constexpr,
    OUT: tl.constexpr,
):
    """A row's top K of REAL candidates read as [source, row, PER_SRC] keys
    (or fp32 pairs), in key order: ids and logits, or fp32 pairs."""
    row = tl.program_id(0)
    off = tl.arange(0, CANDIDATES)
    at = (off // PER_SRC) * src_stride + row * row_stride + off % PER_SRC
    real = off < REAL
    if SRC_PAIRS:
        logit = tl.load(src + 2 * at, mask=real, other=0.0)
        gid = tl.load(src + 2 * at + 1, mask=real, other=0.0).to(tl.int32, bitcast=True)
        keys = _vocab_key(logit, gid, real)
    else:
        keys = tl.load(src + at, mask=real, other=0)
    winners = tl.topk(keys, BLOCK_T)
    logit, gid = _key_logit_id(winners)
    t = tl.arange(0, BLOCK_T)
    keep = t < K
    if OUT == 0:
        tl.store(out_a + row * K + t, gid, mask=keep)
        tl.store(out_b + row * K + t, logit, mask=keep)
    else:
        pair = out_a + (row * K + t) * 2
        tl.store(pair, logit, mask=keep)
        tl.store(pair + 1, gid.to(tl.int32).to(tl.float32, bitcast=True), mask=keep)


def _merge(src, src_stride, row_stride, rows, per_src, real, top_k, src_pairs, out):
    device = src.device
    if out == _OUT_IDS:
        a = torch.empty((rows, top_k), dtype=torch.int64, device=device)
        b = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    else:
        a = b = torch.empty((rows, top_k, 2), dtype=torch.float32, device=device)
    if rows:
        _merge_topk_kernel[(rows,)](
            src,
            src_stride,
            row_stride,
            a,
            b,
            K=top_k,
            PER_SRC=per_src,
            REAL=real,
            CANDIDATES=triton.next_power_of_2(real),
            BLOCK_T=triton.next_power_of_2(top_k),
            SRC_PAIRS=src_pairs,
            OUT=out,
            num_warps=_MERGE_TOPK_NUM_WARPS,
        )
    return (a, b) if out == _OUT_IDS else a


def local_topk(
    logits: torch.Tensor,  # [rows, width] this rank's vocab shard (row stride free)
    top_k: int,
    vocab_start: int,
    num_embeddings: int,
    pairs: bool,
):
    """This shard's top ``top_k``, ids from ``vocab_start``, those at or past
    ``num_embeddings`` (padding) excluded, by logit descending, ties by id
    ascending: ``(ids int64, logits fp32)``, or with ``pairs`` the
    ``[rows, top_k, 2]`` fp32 ``(logit, id bits)`` `merge_gathered_topk`
    takes from every rank."""
    rows, width = logits.shape
    if logits.stride(1) != 1:
        raise ValueError("vocab top-k needs contiguous logits rows")
    if vocab_start + width > MAX_VOCAB:
        raise ValueError(f"vocab top-k packs ids below {MAX_VOCAB}")
    if not logits.is_cuda:
        ids = torch.arange(
            vocab_start, vocab_start + width, dtype=torch.int64, device=logits.device
        )
        values = logits.float().masked_fill(ids >= num_embeddings, torch.nan)
        selected_ids, selected = _cpu_topk(values, ids, top_k)
        if not pairs:
            return selected_ids, selected
        return torch.stack(
            (selected, selected_ids.to(torch.int32).view(torch.float32)), dim=-1
        )
    block_t = triton.next_power_of_2(top_k)
    tile = max(block_t, min(TILE, triton.next_power_of_2(width)))
    tiles = triton.cdiv(width, tile)
    keys = torch.empty((rows, tiles, block_t), dtype=torch.int64, device=logits.device)
    if rows:
        _tile_topk_kernel[(rows, tiles)](
            logits,
            logits.stride(0),
            width,
            vocab_start,
            num_embeddings,
            keys,
            TILE=tile,
            LOCAL_BITS=tile.bit_length() - 1,
            BLOCK_T=block_t,
            BF16=logits.dtype == torch.bfloat16,
            num_warps=_TILE_TOPK_NUM_WARPS,
        )
    real = tiles * block_t
    return _merge(
        keys,
        block_t,
        real,
        rows,
        block_t,
        real,
        top_k,
        False,
        _OUT_PAIRS if pairs else _OUT_IDS,
    )


def merge_gathered_topk(gathered: torch.Tensor, world: int, top_k: int):
    """The global top ``top_k`` of every rank's `local_topk` pairs, gathered
    rank-major as ``[world * rows, top_k, 2]`` fp32: ``(ids int64, logits
    fp32)``, by logit descending, ties by id ascending."""
    rows = gathered.shape[0] // world
    if gathered.dtype != torch.float32 or not gathered.is_contiguous():
        raise ValueError("gathered vocab top-k pairs must be contiguous fp32")
    if not gathered.is_cuda:
        sources = gathered.view(world, rows, top_k, 2).permute(1, 0, 2, 3)
        values = sources[..., 0].reshape(rows, world * top_k)
        ids = (
            sources[..., 1]
            .contiguous()
            .view(torch.int32)
            .to(torch.int64)
            .reshape(rows, world * top_k)
        )
        return _cpu_topk(values, ids, top_k)
    return _merge(
        gathered, rows * top_k, top_k, rows, top_k, world * top_k, top_k, True, _OUT_IDS
    )
