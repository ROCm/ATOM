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

Under a token graph only AITER's FP4 launch breaks: its plan follows the step's
requests, which a token bucket does not fix. Everything else -- the bands, the
FP8 launch, the top-k, FP4 decode rows that leave no logits (`DecodeTopkRows`) --
follows the rows alone and is recorded.
"""

import functools
import logging

import torch
from aiter import cp_gather_indexer_k_quant_cache, dtypes
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl import flydsl_fp8_paged_mqa_logits, flydsl_pa_mqa_logits_fp4
from aiter.ops.topk import top_k_per_row_decode, top_k_per_row_prefill
from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits
from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

from atom.distributed.dcp_utils import get_dcp_group
from atom.model_ops import k31_kern as _k31_kern
from atom.utils import envs, forward_context
from atom.utils.region_graph import eager_region

from . import topk_bylen
from .layout import MFMA, NATURAL
from .rows import DecodeTopkRows, IndexCache, IndexRows

# gfx1250 scores the FP8 plane with FlyDSL's paged MQA logits (8-row pages
# included); it reads the same packed preshuffled pages as the Triton kernel
# and takes the same arguments.
_fp8_paged_mqa_logits = (
    flydsl_fp8_paged_mqa_logits
    if get_gfx() == "gfx1250"
    else deepgemm_fp8_paged_mqa_logits
)


# AITER's FlyDSL paged FP8 kernel for gfx950: 32 heads of 128, at most 8 rows a
# request. A request's 64-row tiles are cut into slices, three a CU.
_FLYDSL_FP8_HEADS, _FLYDSL_FP8_MAX_ROWS, _FLYDSL_FP8_SLICES_A_CU = (32, 128), 8, 3
_FLYDSL_FP8_TILE_ROWS = 64


def _flydsl_fp8_split(query, requests: int, group: int, cache, width: int) -> int:
    """Slices a request for the gfx950 FlyDSL kernel, 0 where it does not serve.

    The count is explicit because the kernel's own choice reads the longest
    context back to the host, which a recorded step cannot do; it follows the
    batch and the plane alone, so a graph's replays agree with its capture."""
    if (
        not envs.ATOM_INDEX_FP8_FLYDSL
        or tuple(query.shape[-2:]) != _FLYDSL_FP8_HEADS
        or group > _FLYDSL_FP8_MAX_ROWS
        or get_gfx() != "gfx950"
        or not _flydsl_fp8_reads(cache.rows_per_block, cache.values.shape[-1])
    ):
        return 0
    slices = _FLYDSL_FP8_SLICES_A_CU * _cu_count(query.device.index or 0)
    return max(1, min(-(-width // _FLYDSL_FP8_TILE_ROWS), -(-slices // requests)))


@functools.cache
def _flydsl_fp8_reads(rows_per_block: int, index_dim: int) -> bool:
    """Whether this AITER's kernel takes a cache of such pages. One without
    `supports_pages` reads 64 rows of 132 bytes only, while ATOM pads a row to
    144: said once, since the switch then changes nothing."""
    try:
        from aiter.ops.flydsl.kernels.mqa_logits.fp8_paged_mqa_logits_gfx950 import (
            supports_pages,
        )
    except ImportError:
        reads = (rows_per_block, index_dim) == (_FLYDSL_FP8_TILE_ROWS, 132)
    else:
        reads = supports_pages(rows_per_block, index_dim)
    if not reads:
        logging.getLogger("atom").warning(
            "ATOM_INDEX_FP8_FLYDSL: this aiter's kernel does not read index pages "
            "of %d rows of %d bytes; the Triton one scores them",
            rows_per_block,
            index_dim,
        )
    return reads


@functools.cache
def _cu_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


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
    slots=None,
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
    assume rows in order, do not apply.
    `slots` (`topk_bylen.DecodeSlots`): a decode's top-k that can look its ids'
    cache slots up writes them there and counts the rows it did."""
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
        _score_concat_passes(query, weights, cache, rows, topk, stable, out)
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
            slots if out is mine else None,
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
    slots=None,
):
    """Paged rows, band by band into the plane, each band top-k'd at once -- or, FP4
    rows with `launches`, their top-k alone where nothing else is asked for."""
    if rows.launches:
        logits_read = on_band is not None or band_topk is not None
        if not (stable or logits_read) and _score_launches(
            query, weights, cache, rows, weight_scale, out, slots
        ):
            return
        rows = rows.banded()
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
            requests = count // group
            keys = query[span].view(requests, group, weights.shape[1], query.shape[-1])
            served = envs.ATOM_INDEX_FP8_STREAM and _stream_decode(
                keys,
                cache.values.view(torch.uint8),
                weights[span],
                scores,
                rows.row_ends[items],
                rows.row_tables[items],
            )
            if not served:
                _fp8_paged_band(keys, cache, weights[span], scores, rows, items)
        if on_band is not None:
            on_band(scores, span)
        if offsets is None:
            if (
                envs.ATOM_INDEX_TOPK_BYLEN
                and not stable
                and topk_bylen.topk_decode(
                    scores, group, rows.row_ends[items], out[span], topk, slots, first
                )
            ):
                continue
            if not stable and _sampled_topk_paged(
                scores, group, rows.row_ends[items], out[span], topk
            ):
                continue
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


def _fp8_paged_band(keys, cache, weights, scores, rows, items):
    """A band's logits by AITER's paged FP8 kernels."""
    requests, group = keys.shape[:2]
    split = _flydsl_fp8_split(keys, requests, group, cache, rows.width)
    pages = cache.values.view(torch.uint8) if split else cache.values
    (flydsl_fp8_paged_mqa_logits if split else _fp8_paged_mqa_logits)(
        keys,
        pages.unsqueeze(-2),
        weights,
        scores,
        rows.row_ends[items],
        rows.row_tables[items],
        rows.width,
        KVBlockSize=cache.rows_per_block,
        Preshuffle=True,
        **({"SplitKV": split} if split else {}),
    )


@functools.cache
def _say_refused(switch: str, why: str, what="AITER scores this band") -> None:
    """Said once a reason: a switch that quietly does nothing looks like no gain."""
    logging.getLogger("atom").warning("%s: %s: %s", switch, what, why)


def _stream_decode(*band) -> bool:
    """A paged band by `index_stream`'s decode kernel (`ATOM_INDEX_FP8_STREAM`),
    which takes 1-8 rows a request; False, nothing done, where it does not serve."""
    from atom.model_ops import index_stream

    why = index_stream.decode_refusal(*band)
    if why is not None:
        _say_refused("ATOM_INDEX_FP8_STREAM", why)
        return False
    index_stream.score_decode(*band)
    return True


def _stream_prefill(query, keys, scales, weights, starts, ends, out, offsets):
    """`index_stream`'s scorer of a pass's bands (`ATOM_INDEX_FP8_STREAM_PREFILL`),
    bit for bit the logits of `_k31_kern.mqa`: called with a band's rows of the same
    pass, it says whether it took them. Asked once a pass, since P runs eagerly and
    the bands differ in their rows alone; None where it does not serve."""
    from atom.model_ops import index_stream

    scales = scales.view(-1)
    why = index_stream.prefill_refusal(
        query, keys, scales, weights, starts, ends, out, offsets
    )
    if why is not None:
        _say_refused("ATOM_INDEX_FP8_STREAM_PREFILL", why)
        return None

    def score(query, weights, starts, ends, offsets) -> bool:
        if query.shape[0] < index_stream.BLOCK_ROWS:
            return False
        index_stream.score_prefill(
            query, keys, scales, weights, starts, ends, out, offsets
        )
        return True

    return score


def _stream_topk_prefill(
    p, width, query, weights, keys, scales, starts, ends, workspace, out
):
    """The bands of pass `p` (their places in `p.bands`) whose top-k
    `index_stream.prefill_topk` took (`ATOM_INDEX_SCORE_TOPK_PREFILL`): it scores
    and selects without writing the logits, whose plane it works in. `query`,
    `weights` and `out` are the step's rows, `starts` and `ends` the pass's; `width`
    bounds a row whose band states no stride. No band where none is large enough,
    which is seen before any tensor is touched, or where it does not serve, and
    why is said once."""
    from atom.model_ops.index_stream import prefill_topk

    strides = p.strides or (min(width, p.keys),) * len(p.bands)
    taken = []
    for first, end, longest, bands in prefill_topk.merge_bands(
        p.bands, strides, workspace.numel()
    ):
        span, local = slice(first, end), slice(first - p.lo, end - p.lo)
        rows = (query[span], keys, scales.view(-1), weights[span])
        rows += (starts[local], ends[local])
        if not taken:  # asked once a pass: its launches differ in their rows alone
            why = prefill_topk.topk_refusal(*rows, workspace, out.shape[1])
            if why is not None:
                _say_refused("ATOM_INDEX_SCORE_TOPK_PREFILL", why)
                break
        prefill_topk.topk_prefill(*rows, out[span], workspace, longest=longest)
        taken += bands
    return taken


def _score_launches(query, weights, cache, rows, weight_scale, out, slots) -> bool:
    """Every row's top-k by `index_stream.prefill_topk_fp4`, a launch of the step's
    at a time (`ATOM_INDEX_SCORE_TOPK_PREFILL`): it reads the keys where they lie and
    works in the plane the logits would have filled. A decode's rows, and with `slots`
    their ids' cache slots, by `_score_decode_topk`. False, nothing done, where it
    does not serve, and why is said once."""
    if isinstance(rows.launches[0], DecodeTopkRows):
        return _score_decode_topk(
            query, weights, cache, rows.launches[0], weight_scale, out, slots
        )
    from atom.model_ops.index_stream import prefill_topk_fp4

    values, scales = (part.squeeze(1) for part in query)
    workspace = rows.workspace.packed_logits()
    calls = []
    # The order alone counts, so the kernels leave the scale out.
    why = None if weight_scale > 0 else "head weights scaled by zero or less"
    for launch, tables, starts, ends in rows.launches:
        span = slice(launch.first, launch.end)
        args = (values[span], scales[span], cache.values, cache.scales, weights[span])
        args += (tables, starts, ends, out[span], workspace)
        host = {
            "block_rows": cache.rows_per_block,
            "request_rows": launch.request_rows,
            "request_keys": launch.request_keys,
        }
        why = why or prefill_topk_fp4.topk_refusal(*args, **host)
        calls.append((args, host))
    if why is not None:
        _say_refused("ATOM_INDEX_SCORE_TOPK_PREFILL", why)
        return False
    for args, host in calls:
        prefill_topk_fp4.topk_prefill_fp4(*args, **host)
    return True


def _score_decode_topk(query, weights, cache, step, weight_scale, out, slots) -> bool:
    """A decode step's top-k by `index_stream.decode_topk_fp4`, and with `slots` its
    ids' cache slots (`ATOM_INDEX_SCORE_TOPK_DECODE`). Its launches read the keys where
    they lie, and on the device all that differs from step to step, so a graph records
    them. False, nothing done, where they do not serve, and why is said once."""
    from atom.model_ops.index_stream import decode_topk_fp4

    switch, maps = "ATOM_INDEX_SCORE_TOPK_DECODE", None
    # A padded step's query has more rows than are scored.
    count = step.row_ends.shape[0]
    values, scales = (part[:count].squeeze(1) for part in query)
    args = (values, scales, cache.values, cache.scales, weights[:count])
    args += (step.block_tables, step.row_ends, out, step.workspace)
    if slots is not None:
        no_slots = slots.refusal(count)
        if no_slots is None:
            maps = slots.tensors()
        else:
            _say_refused(switch, no_slots, "the ids' slots keep their launch")
    host = {"group": step.next_n, "block_rows": cache.rows_per_block, "slots": maps}
    # The order alone counts, so the kernels leave the scale out.
    why = None if weight_scale > 0 else "head weights scaled by zero or less"
    why = why or decode_topk_fp4.topk_refusal(*args, **host)
    if why is not None:
        _say_refused(switch, why)
        return False
    decode_topk_fp4.topk_decode_fp4(*args, **host)
    if maps is not None:
        slots.written += count
    return True


def _sampled_topk_paged(scores, group, row_ends, out, topk) -> bool:
    """A decode band's top-k by aiter's sampled kernels, which read a row once
    where the one-block radix kernel reads it once a pass; False, nothing done,
    for a shape they do not take. A request's `group` rows end one column after
    another, the last at the request's own end."""
    count = scores.shape[0]
    if not envs.ATOM_INDEX_TOPK_SAMPLED:
        return False
    kernel = _sampled_kernel(count, scores.stride(0), topk, scores.device)
    if kernel is None:
        return False
    starts = _held(("starts", scores.device), lambda d: torch.zeros(16384, **d))
    steps = _held((group, scores.device), lambda d: torch.arange(1 - group, 1, **d))
    if starts is None or steps is None or count > starts.shape[0]:
        return False
    if group > 1:
        row_ends = (row_ends.view(-1, 1) + steps).view(-1)
    stride = scores.stride(0)
    kernel(scores, starts[:count], row_ends, out, None, count, stride, 1, k=topk)
    return True


_HELD: dict = {}


def _held(key, make):
    """An int32 constant kept for the server's life, `key` its name and device.
    None when a graph capture would be its first use: a capture records the fill
    without running it, so the values would be missing until that graph replays.
    The eager run ATOM makes before every capture creates it."""
    if key not in _HELD:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        _HELD[key] = make({"dtype": torch.int32, "device": key[1]})
    return _HELD[key]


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
        selected = ()
        if envs.ATOM_INDEX_SCORE_TOPK_PREFILL and not stable:
            selected = _stream_topk_prefill(
                p,
                rows.width,
                query,
                weights,
                k_fp8,
                k_scale,
                starts,
                ends,
                scores,
                out,
            )
        stream = None
        if envs.ATOM_INDEX_FP8_STREAM_PREFILL and len(selected) < len(p.bands):
            stream = _stream_prefill(
                query[lo:hi],
                k_fp8,
                k_scale,
                weights[lo:hi],
                starts,
                ends,
                scores,
                rows.packed_offsets[lo:hi],
            )
        for band, (first, end) in enumerate(p.bands):
            if band in selected:
                continue
            span, local = slice(first, end), slice(first - lo, end - lo)
            offsets = rows.packed_offsets[span]
            if stream is None or not stream(
                query[span], weights[span], starts[local], ends[local], offsets
            ):
                (_k31_kern.mqa or fp8_mqa_logits)(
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
            if (
                p.strides is not None
                and not stable
                and _sampled_topk(
                    scores, rows.row_ends[span], out[span], p.strides[band], topk
                )
            ):
                continue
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


# Where aiter's sampled top-k beats its one-block kernel on uniform rows (MI355X,
# aiter/ops/topk.py `_sampled_takes`): wide rows, or this much work in all.
_SAMPLED_MIN_WIDTH, _SAMPLED_MIN_WORK = 131072, 1 << 28


def _sampled_topk(scores, row_ends, out, stride, topk) -> bool:
    """A uniform band's top-k by aiter's sampled kernels, which read a row once
    where the one-block radix kernel reads it once a pass; False, nothing done,
    for a band they do not take. Ids are the row's own, `-1` past a short row."""
    n = row_ends.shape[0]
    if stride < _SAMPLED_MIN_WIDTH and n * stride < _SAMPLED_MIN_WORK:
        return False
    kernel = _sampled_kernel(n, stride, topk, scores.device)
    if kernel is None:
        return False
    plane = scores[: n * stride].view(n, stride)
    kernel(plane, _row_zeros(n, out.device), row_ends, out, None, n, stride, 1, k=topk)
    return True


@functools.lru_cache(maxsize=1024)
def _sampled_kernel(rows, stride, topk, device):
    """aiter's `top_k_per_row_prefill_sampled` if it serves the shape there: for
    prefill bands (`_sampled_topk`) and paged decode bands alike."""
    try:
        from aiter.ops.topk import (
            top_k_per_row_prefill_sampled,
            topk_sampled_supports,
        )
    except ImportError as error:
        logging.getLogger("atom").warning(
            "ATOM_INDEX_TOPK_SAMPLED: this aiter has no sampled top-k (%s)", error
        )
        return None
    if topk_sampled_supports(rows, stride, topk, device.index or 0):
        return top_k_per_row_prefill_sampled
    return None


def _row_zeros(rows, device):
    """`rows` int32 zeros, a view of a buffer held for the server's life."""
    held = _ROW_ZEROS.get(device)
    if held is None or held.shape[0] < rows:
        held = torch.zeros(max(rows, 16384), dtype=torch.int32, device=device)
        _ROW_ZEROS[device] = held
    return held[:rows]


_ROW_ZEROS: dict = {}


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
    (`IndexRows.fp4_bands`): a token graph's break. `offsets`: packed rows. A replay
    hands over every row of its bucket, of which a padded step planned only the first
    ones, and the step of a rank without a request none."""
    if band >= len(rows.fp4_bands):
        return scores
    launch = rows.fp4_bands[band]
    planned = launch["row_ends"].shape[0]
    values, scales = values[:planned], scales[:planned]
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
