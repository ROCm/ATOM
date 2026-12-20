# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Index scoring and top-k: the one entry every DSA indexer scores through.

Paged rows (decode, and FP4 prefill) are each their own item with their own
bound: FP8 reads a row's keys off its own block-table row -- or a request's
`next_n` rows read their request's together -- and FP4 scores a request's
rows together off the request's table, sharing each key load. FP8 prefill
instead gathers its requests' keys end to end and scores them densely
(`ConcatKeys`), which reads each key once for all of a request's rows. Either
way rows run in bands of the plane they were cut to, each band top-k'd as
soon as it is scored, so nothing wider than one band is ever live. The result
is `[rows, topk]` int32 column ids local to the row's request, `-1` past a
row's bound; split across ranks (`RowSplit`: DCP, or TP for a TP-replicated
indexer) each rank scores its share of the rows and the selections are
all-gathered in place -- striped shares left rank-major, slot after slot.

Under a token graph only the FP4 launch breaks: its plan follows the step's
requests, which a token bucket does not fix. Everything else -- the bands, the
FP8 launch, the top-k -- follows the rows alone and is recorded.
"""

import functools
import logging

import torch
from aiter import cp_gather_indexer_k_quant_cache, dtypes
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl import flydsl_fp8_paged_mqa_logits, flydsl_pa_mqa_logits_fp4
from aiter.ops.topk import top_k_per_row_decode, top_k_per_row_prefill

try:  # aiter's HIP gfx950 prefill logits (#7183)
    from aiter.ops.fp8_mqa_logits import fp8_mqa_logits as _hip_fp8_mqa_logits
    from aiter.ops.fp8_mqa_logits import is_supported as _hip_fp8_mqa_supported
except ImportError:
    _hip_fp8_mqa_logits = _hip_fp8_mqa_supported = None
try:  # its sampled top-k, and top_k_per_row_prefill's own door to it
    from aiter.ops.topk import (
        _SAMPLED_PREFILL_MAX_ROWS,
        _should_use_sampled_prefill,
        top_k_per_row_prefill_sampled,
        topk_sampled_supports,
        topk_sampled_workspace_size,
    )
except ImportError:
    _should_use_sampled_prefill = None
from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits
from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

from atom.distributed.dcp_utils import get_dcp_group
from atom.utils import envs, forward_context
from atom.utils.region_graph import eager_region

from .layout import MFMA, NATURAL
from .rows import IndexCache, IndexRows
from .workspace import dense_band_rows

logger = logging.getLogger("atom")

# gfx1250 scores the FP8 plane with FlyDSL's paged MQA logits (8-row pages
# included); it reads the same packed preshuffled pages as the Triton kernel
# and takes the same arguments.
_fp8_paged_mqa_logits = (
    flydsl_fp8_paged_mqa_logits
    if get_gfx() == "gfx1250"
    else deepgemm_fp8_paged_mqa_logits
)


def score_topk(
    query,
    weights: torch.Tensor,
    cache: IndexCache,
    rows: IndexRows,
    *,
    topk: int,
    weight_scale: float = 1.0,
    stable: bool = False,
    on_band=None,
    band_topk=None,
    out: torch.Tensor | None = None,
    request_local: bool = True,
) -> torch.Tensor:
    """`[rows.out_rows, topk]` int32 of `rows`' query rows against `cache`,
    each band scored into the plane the rows were cut to (`rows.workspace`).
    `request_local=False` leaves FP8 concat rows' ids as places in the
    gathered run, for a consumer that subtracts `rows.concat.row_starts`
    itself (MLA's prefill slot conversion).

    FP8: `query` [rows, heads, dim] e4m3 and `weights` [rows, heads] fp32 with
    the query scale folded in. FP4: `query` is `(values, scales)`, each
    [rows, 1, ...], and the kernel applies `weight_scale` to `weights`.

    `on_band(scores, span)`, when given, sees each band's logits before its
    top-k: a scorer that reads more than the top-k off them (a layer picking
    its successors' candidate blocks) does it there. `band_topk(scores,
    span, out, row_starts, row_ends)`, when given, may take a packed band's
    top-k itself (into `out`, the band's rows) and returns whether it did;
    the plain per-row top-k runs otherwise. FP8 concat rows' keys
    are gathered here, packed ones pass by pass (`rows.passes`), every rank
    its share of each pass.

    A striped split (`RowSplit.striped`) scores this rank's rows of `query`
    and `weights` into its slot and returns the gathered slots rank-major:
    slot r holds rows r, r + world, ..., so row i sits at
    `(i % world) * stride + i // world` (`csa_translate_pack` reads it
    there). `out`, `on_band`, `band_topk` and `request_local=False`, which
    assume rows in order, do not apply."""
    split = rows.split
    if split.stripe:
        if not (
            out is None and on_band is None and band_topk is None and request_local
        ):
            raise ValueError(
                "a striped split returns its rows rank-major, not in place"
            )
        query, weights = _stripe_rows(query, weights, cache, split)
    if out is None:
        out = torch.empty(rows.out_rows, topk, dtype=torch.int32, device=weights.device)
    if rows.passes is not None:
        # A dense plan lists each pass's requests (`ConcatPass.requests`); the
        # packed default leaves them empty, so it costs one attribute read.
        dense = not stable and bool(rows.passes and rows.passes[0].requests)
        if not (
            dense and _score_concat_passes_dense(query, weights, cache, rows, topk, out)
        ):
            _score_concat_passes(query, weights, cache, rows, topk, stable, out)
        elif envs.ATOM_DSA_PREFILL_DENSE_HIP_CHECK:
            _check_dense_selection(query, weights, cache, rows, topk, out)
        if not request_local:  # places in the step's gathered run
            n = rows.row_ends.shape[0]
            picked, starts = out[:n], rows.concat.row_starts[:n].unsqueeze(1)
            torch.where(picked < 0, picked, picked + starts, out=picked)
        return out
    mine = out[split.slot : split.slot + split.stride] if split.stripe else out
    if rows.concat is not None:
        _score_concat(query, weights, cache, rows, topk, stable, mine, request_local)
    else:
        _score_paged(
            query,
            weights,
            cache,
            rows,
            topk,
            weight_scale,
            stable,
            on_band,
            mine,
            band_topk,
        )
    _gather_split(out, split)
    return out


def _stripe_rows(query, weights, cache, split):
    """This rank's rows of a striped split, every `world`-th from its rank.
    The FP4 kernels assert dense rows, so those are copied into new ones:
    `.contiguous()` hands a single row back as is, the stripe's stride and
    all. FP8 reads them strided."""
    rows = slice(split.rank, None, split.world)
    if cache.fp4:
        values, scales = query
        return (
            (_dense(values[rows]), _dense(scales[rows])),
            _dense(weights[rows]),
        )
    return query[rows], weights[rows]


def _dense(x):
    return x.clone(memory_format=torch.contiguous_format)


def _gather_split(out, split):
    """Every rank's rows into `out`, in place: the input is this rank's own
    slot inside the output, the form RCCL supports, so apart from what RCCL
    sets aside on a group's first all-gather, the gather allocates and
    copies nothing. A slot's tail past its rank's rows is never used
    (`IndexRows.out_rows`). A world of one already holds them all."""
    if split.world == 1:
        return
    group = get_tp_group() if split.group == "tp" else get_dcp_group()
    _all_gather_slot(out, split.stride, split.rank, split.world, group)


def _all_gather_slot(buffer, stride, rank, world, group):
    """The `world` slots of `stride` rows at the front of `buffer`, gathered
    in place from this rank's own slot."""
    region = buffer[: stride * world]
    torch.distributed.all_gather_into_tensor(
        region, region[rank * stride : (rank + 1) * stride], group=group.device_group
    )


def _score_paged(
    query,
    weights,
    cache,
    rows,
    topk,
    weight_scale,
    stable,
    on_band,
    out,
    band_topk=None,
):
    """Paged rows, band by band into the plane, each band top-k'd at once."""
    workspace = rows.workspace
    # Without a workspace (rows cut to the logits budget alone), one band's
    # plane for the call, a short band a prefix of it.

    plane = (
        None
        if workspace is not None or not rows.bands
        else torch.empty(
            max(end - first for first, end in rows.bands),
            rows.width,
            dtype=torch.float32,
            device=weights.device,
        )
    )
    group = rows.next_n
    for index, (first, end) in enumerate(rows.bands):
        count, span = end - first, slice(first, end)
        # A band's bounds and tables: its rows', or its requests' when a
        # request's rows share them.
        items = slice(first // group, end // group)
        if rows.packed_offsets is not None:
            scores = workspace.packed_logits()
            offsets = rows.packed_offsets[span]
        else:
            scores = (
                plane[:count]
                if plane is not None
                else workspace.logits(count, rows.width)
            )
            offsets = None
        if cache.fp4:
            values, scales = query
            _fp4_band_logits(
                values[span],
                scales[span],
                weights[span],
                cache,
                scores,
                offsets,
                weight_scale,
                index,
                rows,
            )
        else:
            _fp8_paged_mqa_logits(
                query[span].view(
                    count // group, group, weights.shape[1], query.shape[-1]
                ),
                cache.values.unsqueeze(-2),
                weights[span],
                scores,
                rows.row_ends[items],
                rows.row_tables[items],
                rows.width,
                KVBlockSize=cache.rows_per_block,
                Preshuffle=True,
            )
        if on_band is not None:
            on_band(scores, span)
        if offsets is None:
            top_k_per_row_decode(
                scores,
                group,
                rows.row_ends[items],
                out[span],
                count,
                scores.stride(0),
                scores.stride(1),
                k=topk,
                stable=stable,
                max_row_len=rows.width,
            )
        elif band_topk is None or not band_topk(
            scores, span, out[span], offsets, rows.row_ends[span]
        ):
            # Packed: a row's logits start at its offset; the top-k is told
            # the plane width the rows stand for and bounded by it, so it
            # picks the kernel the unpacked plane would.
            top_k_per_row_decode(
                scores,
                1,
                rows.row_ends[span],
                out[span],
                count,
                0,
                1,
                k=topk,
                stable=stable,
                row_starts=offsets,
                plane_width=rows.width,
                max_row_len=rows.width,
            )


def _score_concat_passes(query, weights, cache, rows, topk, stable, out):
    """Packed FP8 prefill rows a pass at a time: keys gathered, this rank's rows
    scored band by band, selections all-gathered. Ids are request-local."""
    keys, scores = rows.concat, rows.workspace.packed_logits()
    for p in rows.passes:
        lo, hi = p.lo, p.hi
        if not p.stride:
            continue  # no rows in the pass, alike on every DCP rank
        k_fp8, k_scale = _gather_pass_keys(cache, keys, p)
        # Each row's key range within the pass; PCP padding (start 0, no
        # keys) stays empty.
        starts = (keys.row_starts[lo:hi] - p.key_base).clamp_min_(0)
        ends = starts + rows.row_ends[lo:hi]
        for first, end in p.bands:
            span, local = slice(first, end), slice(first - lo, end - lo)
            offsets = rows.packed_offsets[span]
            fp8_mqa_logits(
                Q=query[span],
                KV=k_fp8,
                kv_scales=k_scale,
                weights=weights[span],
                cu_starts=starts[local],
                cu_ends=ends[local],
                clean_logits=False,
                out=scores,
                out_offsets=offsets,
            )
            # V4.1's packed consumer: a row's ids local to its offset. The
            # width is the longest row, so it bounds every row.
            top_k_per_row_decode(
                scores,
                1,
                rows.row_ends[span],
                out[span],
                end - first,
                0,
                1,
                k=topk,
                stable=stable,
                row_starts=offsets,
                plane_width=rows.width,
                max_row_len=rows.width,
            )
        if p.world > 1:
            _all_gather_slot(
                out[p.row_base :], p.stride, p.rank, p.world, get_dcp_group()
            )


def dense_hip_supported(heads, head_dim) -> bool:
    """Whether aiter has the HIP prefill logits for this indexer on this GPU."""
    if _hip_fp8_mqa_supported is None:
        return False
    return bool(_hip_fp8_mqa_supported(heads, head_dim))


def _sampled_takes(rows, keys, k, device) -> bool:
    """Whether a dense band's top-k is aiter's sampled one: the door
    `top_k_per_row_prefill` opens to it (k range, the per-arch width floor,
    AITER_DISABLE_TOPK_SAMPLED, the shape's support) asked without its row
    cap, and the support at the band's rows. The cap keeps rows that end far
    short of their pitch off `sampled`; a dense band's rows end at most the
    request's rows in the step short of the pitch (an 8192-row chunk: under
    8192 keys, at most 6% of the narrowest pitch `sampled` takes), where it
    led on the first and the last band of a chunk alike (402 to 3072 rows,
    131072 to 1M keys)."""
    if _should_use_sampled_prefill is None:
        return False
    capped = min(rows, _SAMPLED_PREFILL_MAX_ROWS)
    return _should_use_sampled_prefill(
        capped, keys, 1, k, False, device
    ) and _sampled_supports(rows, keys, k, device)


@functools.lru_cache(maxsize=256)
def _sampled_supports(rows, keys, k, device) -> bool:
    return bool(topk_sampled_supports(rows, keys, k, device))


@functools.lru_cache(maxsize=256)
def _sampled_scratch(rows, keys, k) -> int:
    return int(topk_sampled_workspace_size(rows, keys, k))


def _scratch_at(flat, rows, keys, k):
    """The plane bytes past a band's logits, 256-byte aligned, for the sampled
    top-k's scratch; None when they do not fit."""
    at = rows * keys * 4
    at += -(flat.data_ptr() + at) % 256
    size = _sampled_scratch(rows, keys, k)
    if at + size > flat.numel() * 4:
        return None
    return flat.view(torch.uint8)[at : at + size]


def _dense_band(rows, keys, flat, topk, gpu) -> int:
    """A request's dense band rows, room left in the plane for the sampled
    top-k's scratch where a band takes it. 0 when a band (a full one or the
    last) takes it and its scratch cannot fit: `top_k_per_row_prefill` would
    then route the band to `sampled` all the same and allocate the scratch
    outside the plane, so the step is scored packed instead."""
    band = dense_band_rows(rows, keys, flat.numel())
    if _sampled_takes(band, keys, topk, gpu):
        scratch_of = functools.partial(_sampled_scratch, keys=keys, k=topk)
        band = dense_band_rows(rows, keys, flat.numel(), scratch_of)
        if not band:
            return 0
    for m in (band, rows % band):
        taken = m and _sampled_takes(m, keys, topk, gpu)
        if taken and _scratch_at(flat, m, keys, topk) is None:
            return 0
    return band


_zero_starts: dict = {}


def _row_starts(rows, device):
    """`rows` zeros, the dense view's row starts: one buffer per device, only
    read, grown when a step needs more."""
    zeros = _zero_starts.get(device)
    if zeros is None or zeros.numel() < rows:
        zeros = torch.zeros(max(rows, 8192), dtype=torch.int32, device=device)
        _zero_starts[device] = zeros
    return zeros[:rows]


def _dense_eligible(query, weights, rows):
    """Planned dense (`ConcatPass.requests`) and in the HIP kernel's form."""
    passes = rows.passes
    return (
        passes
        and all(p.requests or p.lo == p.hi for p in passes)
        and any(p.requests for p in passes)
        and not isinstance(query, tuple)
        and query.dtype == dtypes.fp8
        and weights.dtype == torch.float32
        and query.is_contiguous()
        and weights.is_contiguous()
        and rows.workspace is not None
    )


def _score_concat_passes_dense(query, weights, cache, rows, topk, out) -> bool:
    """`ATOM_DSA_PREFILL_DENSE_HIP`: each request's rows scored into a dense
    `[rows, keys]` view of the plane -- the HIP kernel on long requests, the
    Triton/Gluon one on short ones -- then a per-row top-k over it: aiter's
    sampled selector where its door takes the band (`_sampled_takes`), its
    scratch in the plane past the band's logits, else `top_k_per_row_prefill`.
    Ids are request-local, as the packed path leaves them. False (nothing
    done) when the step was not planned dense, or a band would take the
    sampled selector without room for its scratch (`_dense_band`)."""
    if not _dense_eligible(query, weights, rows):
        return False
    min_keys = envs.ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS
    flat = rows.workspace.packed_logits()
    device = query.device
    gpu = device.index or 0
    bands = {}  # every request's band before any scoring: or the step is packed
    for p in rows.passes:
        for r0, r1, c0, c1 in p.requests:
            if c1 > c0:
                bands[r0] = _dense_band(r1 - r0, c1 - c0, flat, topk, gpu)
                if not bands[r0]:
                    return False
    zeros = _row_starts(
        max(r1 - r0 for p in rows.passes for r0, r1, _, _ in p.requests), device
    )
    for p in rows.passes:
        if not p.requests:
            continue
        k_fp8, k_scale = _gather_pass_keys(cache, rows.concat, p)
        k_scale = k_scale.view(-1)
        for r0, r1, c0, c1 in p.requests:
            n = c1 - c0
            if n <= 0:
                out[r0:r1].fill_(-1)
                continue
            kv, kv_scale = k_fp8[c0:c1], k_scale[c0:c1]
            band = bands[r0]
            for a in range(r0, r1, band):
                b = min(a + band, r1)
                m = b - a
                plane = flat[: m * n].view(m, n)
                starts, ends = zeros[:m], rows.row_ends[a:b]
                if n >= min_keys:
                    _hip_fp8_mqa_logits(
                        query[a:b],
                        kv,
                        kv_scale,
                        weights[a:b],
                        starts,
                        ends,
                        clean_logits=False,
                        out=plane,
                    )
                else:
                    fp8_mqa_logits(
                        Q=query[a:b],
                        KV=kv,
                        kv_scales=kv_scale,
                        weights=weights[a:b],
                        cu_starts=starts,
                        cu_ends=ends,
                        clean_logits=False,
                        out=plane,
                    )
                scratch = None  # fits wherever it is taken (`_dense_band`)
                if _sampled_takes(m, n, topk, gpu):
                    scratch = _scratch_at(flat, m, n, topk)
                if scratch is not None:
                    top_k_per_row_prefill_sampled(
                        plane,
                        starts,
                        ends,
                        out[a:b],
                        None,
                        m,
                        n,
                        1,
                        k=topk,
                        workspace=scratch,
                    )
                else:
                    top_k_per_row_prefill(
                        plane, starts, ends, out[a:b], None, m, n, 1, k=topk
                    )
    return True


_dense_checks = 0


def _check_dense_selection(query, weights, cache, rows, topk, out):
    """Debug (`ATOM_DSA_PREFILL_DENSE_HIP_CHECK`): rescore the step on the
    packed path and log how much of its selection the dense one kept."""
    global _dense_checks
    n = rows.row_ends.shape[0]
    ref = torch.full_like(out[:n], -1)
    _score_concat_passes(query, weights, cache, rows, topk, False, ref)
    got = out[:n].sort(1).values
    want = ref.sort(1).values
    at = torch.searchsorted(want, got).clamp_max_(topk - 1)
    hit = ((want.gather(1, at) == got) & (got >= 0)).sum(1)
    valid = (want >= 0).sum(1)
    recall = hit.float() / valid.clamp_min(1).float()
    same = (valid == (got >= 0).sum(1)).all()
    _dense_checks += 1
    logger.info(
        "DSA dense check %d: rows=%d keys<=%d recall mean=%.6f min=%.6f "
        "rows<1=%d counts_equal=%s",
        _dense_checks,
        n,
        rows.width,
        float(recall.mean()),
        float(recall.min()),
        int((recall < 1).sum()),
        bool(same),
    )


def _gather_pass_keys(cache, keys, p):
    """Pass `p`'s keys into the key workspace; under DCP each rank's shard via
    its slot, all-gathered in place and put back in key order."""
    workspace, tables = keys.workspace, keys.block_tables[p.first : p.end]
    k_fp8, k_scale = workspace.keys(p.keys)
    if p.dcp is None:
        dst, dst_scales = k_fp8, k_scale
        cu = keys.cu_committed[p.first : p.end + 1]
        cu = cu - p.key_base if p.key_base else cu
    else:
        local_total, gather_index = p.dcp.local_total, p.dcp.gather_index
        group = get_dcp_group()
        rank, world = group.rank_in_group, group.world_size
        shards, shard_scales = workspace.gathered(world * local_total)
        slot = slice(rank * local_total, (rank + 1) * local_total)
        dst, dst_scales, cu = shards[slot], shard_scales[slot], p.dcp.local_cu
    cp_gather_indexer_k_quant_cache(
        cache.values, dst, dst_scales.view(dtypes.fp8), tables, cu, preshuffle=True
    )
    if p.dcp is None:
        return k_fp8, k_scale
    # fp8 has no collective support; the keys move as bytes.
    shard_bytes = shards.view(torch.uint8)
    _all_gather_slot(shard_bytes, local_total, rank, world, group)
    _all_gather_slot(shard_scales, local_total, rank, world, group)
    torch.index_select(shard_bytes, 0, gather_index, out=k_fp8.view(torch.uint8))
    torch.index_select(shard_scales, 0, gather_index, out=k_scale)
    return k_fp8, k_scale


def _gather_concat(query, cache, keys):
    """The step's requests' committed keys, end to end."""
    k_fp8 = torch.empty(
        (keys.total, query.shape[-1]), device=query.device, dtype=dtypes.fp8
    )
    k_scale = torch.empty((keys.total, 1), device=query.device, dtype=torch.float32)
    cp_gather_indexer_k_quant_cache(
        cache.values,
        k_fp8,
        k_scale.view(dtypes.fp8),  # 4-byte scale rows read as fp8 bytes
        keys.block_tables,
        keys.cu_committed,
        preshuffle=True,
    )
    return k_fp8, k_scale


def _score_concat(query, weights, cache, rows, topk, stable, out, request_local):
    """FP8 prefill against the gathered keys. The top-k reports a key's place
    in the gathered run; less its request's start it is the request's own."""
    keys = rows.concat
    k_fp8, k_scale = _gather_concat(query, cache, keys)
    ends = keys.row_starts + rows.row_ends
    for first, end in rows.bands:
        span = slice(first, end)
        # Allocated by the kernel, a band at a time: a prefill's temporaries
        # are what the memory profile measures, so they are counted already.
        scores = fp8_mqa_logits(
            Q=query[span],
            KV=k_fp8,
            kv_scales=k_scale,
            weights=weights[span],
            cu_starts=keys.row_starts[span],
            cu_ends=ends[span],
            clean_logits=False,
        )
        top_k_per_row_prefill(
            scores,
            keys.row_starts[span],
            ends[span],
            out[span],
            None,
            end - first,
            scores.stride(0),
            scores.stride(1),
            k=topk,
            stable=stable,
        )
    if request_local and rows.bands:
        scored = slice(rows.bands[0][0], rows.bands[-1][1])
        picked, base = out[scored], keys.row_starts[scored].unsqueeze(1)
        torch.where(picked < 0, picked, picked - base, out=picked)


def _live_rows():
    """The step a replayed band serves: the live forward's rows."""
    return {"rows": forward_context.get_forward_context().attn_metadata.index_rows}


@eager_region(live=_live_rows)
def _fp4_band_logits(
    values, scales, weights, cache, scores, offsets, weight_scale, band, rows
):
    """FP4 band `band`'s logits into `scores`, launched as the step planned it
    (`IndexRows.fp4_bands`): a token graph's break. `offsets`: packed rows."""
    launch = rows.fp4_bands[band]
    if cache.layout in (NATURAL, MFMA):
        from aiter.ops.opus.pa_mqa_logits_mxfp4 import mqa_logits_mxfp4

        if weights.dtype != torch.bfloat16:
            raise TypeError(f"OPUS FP4 MQA reads BF16 weights, got {weights.dtype}")
        mqa_logits_mxfp4(
            values.squeeze(1),
            scales.squeeze(1),
            cache.values,
            cache.scales,
            weights,
            weight_scale=weight_scale,
            out=scores,
            out_offsets=offsets,
            **launch,
        )
        return scores
    flydsl_pa_mqa_logits_fp4(
        values,
        scales,
        cache.values,
        cache.scales,
        weights=weights,
        max_seq_len=rows.width,
        weight_scale=weight_scale,
        kv_block_size=cache.rows_per_block,
        out=scores,
        out_offsets=offsets,
        **launch,
    )
    return scores
