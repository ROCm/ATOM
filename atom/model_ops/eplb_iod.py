# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Canonical expert blocks for transferring IOD-local weights between ranks.

Targets AITER's IOD-local MoE layout (ROCm/aiter#8728): each (expert, column,
k-block) unit is a 256 x 128 weight granule (``GRAN = 16 KiB``) paired with its
n32k4 scale unit (``SC_UNIT = 1 KiB``), indexed per ``(expert, column)`` by the
``ENTRY = 16`` int32 phase table returned from ``iod_locality.lookup``.
"""

import contextlib

import numpy as np
import torch


def allow_flydsl_relayout(
    *,
    use_triton_decode: bool,
    has_inplace_expert_reader: bool,
    preload_mode: str,
    enable_rapidserve: bool,
    eplb_enable: bool,
    mori_v2: bool,
    eplb_use_async: bool = False,
) -> bool:
    """Whether AITER may IOD-place a FlyDSL MXFP4 MoE layer's weights.

    Mirrors ATOM#3882's in-place reader guards (Triton decode, explicit
    in-place readers such as mono/SGLang compaction, weight-cache preload, and
    RapidServe), while allowing IOD placement under synchronous EPLB with MoRI
    v2 where ``eplb_iod`` migrates experts in canonical block order.
    """
    if (
        use_triton_decode
        or has_inplace_expert_reader
        or preload_mode != "off"
        or enable_rapidserve
    ):
        return False
    if eplb_enable:
        return bool(mori_v2) and not bool(eplb_use_async)
    return True


def is_iod_placed(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` holds an AITER IOD-placed weight storage."""
    try:
        from atom.model_ops.iod_placement import is_placed
    except ImportError:
        try:
            from aiter.ops.flydsl.iod_locality import is_placed
        except ImportError:
            return False
    return bool(is_placed(tensor))


def shuffle_weight_scale(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    experts_cnt: int | None = None,
    *,
    is_guinterleave: bool = False,
    gate_up: bool = False,
    allow_relayout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shuffle one MXFP4 MoE stage's weight and scale together.

    Uses ``atom.model_ops.iod_placement.moe_shuffle_weight_scale`` when present
    (ATOM#3882), else ``aiter.ops.shuffle.moe_shuffle_weight_scale``
    (ROCm/aiter#8728), falling back to separate weight/scale shuffles on older
    AITER builds.
    """
    try:
        from atom.model_ops.iod_placement import moe_shuffle_weight_scale
    except ImportError:
        try:
            from aiter.ops.shuffle import moe_shuffle_weight_scale
        except ImportError:
            from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

            layout = {"is_guinterleave": is_guinterleave, "gate_up": gate_up}
            return (
                moe_shuffle_weight(weight, experts_cnt=experts_cnt, **layout),
                moe_shuffle_scale(weight_scale, experts_cnt, **layout),
            )
    return moe_shuffle_weight_scale(
        weight,
        weight_scale,
        experts_cnt,
        is_guinterleave=is_guinterleave,
        gate_up=gate_up,
        allow_relayout=allow_relayout,
    )


def migration_maps(locality, weight: torch.Tensor, scale: torch.Tensor):
    """Map canonical per-expert unit blocks to physical IOD blocks.

    Decodes AITER's ``[E, NC, ENTRY]`` int32 phase table (``iod_locality`` from
    ROCm/aiter#8728) into bijective block permutations for ``weight`` (16 KiB
    granules) and ``scale`` (1 KiB scale units). Unpacking with ``unpack``
    places expert ``e``'s units contiguously in slice ``[e]`` in a
    rank-independent ``(column, k_block)`` order suitable for cross-rank EPLB
    P2P transfer; repacking with ``pack`` republishes directly into the
    destination rank's physical IOD layout.
    """
    num_experts, num_rows, packed_cols = weight.shape
    depth = packed_cols * 2
    unit_n = locality.UNIT_N
    unit_k = locality.UNIT_K
    gran = locality.GRAN
    sc_unit = locality.SC_UNIT
    sc_per_gran = locality.SC_PER_GRAN
    entry_words = locality.ENTRY

    table, _, _ = locality.lookup(weight, scale, num_rows, depth, unit_n, unit_k)
    if table is None:
        raise RuntimeError("Requested EPLB IOD migration map for unplaced weight")

    num_cols = num_rows // unit_n
    num_k_blocks = depth // unit_k
    entries = (
        table.detach()
        .cpu()
        .numpy()
        .view(np.uint32)
        .reshape(num_experts, num_cols, entry_words)
    )

    k_idx = np.arange(num_k_blocks, dtype=np.int64)[None, None, :]
    is_split = entries[..., 2:3] != 0
    dom = np.where(
        is_split,
        k_idx & 1,
        (entries[..., 0:1] == np.uint32(0xFFFFFFFF)).astype(np.int64),
    )
    run_idx = np.where(is_split, k_idx >> 1, k_idx)
    g0 = np.where(dom == 0, entries[..., 0:1], entries[..., 1:2]).astype(np.int64)
    g = g0 + run_idx

    # Weight granules (16 KiB each): b_off // GRAN = 2 * g + ((mb >> run_idx) & 1).
    mb0 = entries[..., 4:5].astype(np.uint64) | (
        entries[..., 5:6].astype(np.uint64) << np.uint64(32)
    )
    mb1 = entries[..., 6:7].astype(np.uint64) | (
        entries[..., 7:8].astype(np.uint64) << np.uint64(32)
    )
    mb = np.where(dom == 0, mb0, mb1)
    b_bit = ((mb >> run_idx.astype(np.uint64)) & np.uint64(1)).astype(np.int64)
    b_order = (2 * g + b_bit).ravel()

    # Scale units (1 KiB each): s_off // SC_UNIT = (2*sg + sbit)*SC_PER_GRAN + (g % SC_PER_GRAN).
    sg = (g * sc_unit) // gran
    s0 = (g0 * sc_unit) // gran
    sm = np.where(
        dom == 0,
        entries[..., 8:9].astype(np.uint64),
        entries[..., 9:10].astype(np.uint64),
    )
    s_bit = ((sm >> (sg - s0).astype(np.uint64)) & np.uint64(1)).astype(np.int64)
    s_order = (
        (2 * sg + s_bit) * sc_per_gran + ((g * sc_unit) % gran) // sc_unit
    ).ravel()

    result = {}
    for tensor, width, order in (
        (weight, gran, b_order),
        (scale, sc_unit, s_order),
    ):
        num_blocks = tensor.nbytes // width
        if order.size != num_blocks or not np.array_equal(
            np.sort(order), np.arange(num_blocks)
        ):
            raise RuntimeError("Invalid IOD expert block permutation")
        result[tensor.data_ptr()] = (
            width,
            torch.from_numpy(order).to(tensor.device),
            torch.from_numpy(np.argsort(order)).to(tensor.device),
        )
    return result


def reorder(weights, buffers, *, restore: bool, stream) -> None:
    """Gather into private staging or publish directly in the original IOD layout."""
    for weight, scratch in zip(weights, buffers, strict=True):
        mapping = getattr(weight, "_eplb_iod_map", None)
        if weight.data_ptr() == scratch.data_ptr():
            raise ValueError("EPLB staging cannot alias serving weights")
        context = (
            torch.cuda.stream(stream)
            if stream is not None
            else contextlib.nullcontext()
        )
        with context, torch.no_grad():
            if mapping is None:
                if restore:
                    weight.copy_(scratch)
                else:
                    scratch.copy_(weight)
                continue
            width, unpack, pack = mapping
            blocks = weight.detach().view(torch.uint8).view(-1, width)
            temp = scratch.view(torch.uint8).view_as(blocks)
            if restore:
                torch.index_select(temp, 0, pack, out=blocks)
            else:
                torch.index_select(blocks, 0, unpack, out=temp)
