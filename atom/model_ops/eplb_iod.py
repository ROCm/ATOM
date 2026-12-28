# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Canonical expert blocks for transferring IOD-local weights between ranks.

Targets AITER's IOD-local MoE layout (ROCm/aiter#8728): each (expert, column,
k-block) unit is a 256 x 128 weight granule (``GRAN = 16 KiB``) paired with its
n32k4 scale unit (``SC_UNIT = 1 KiB``), indexed per ``(expert, column)`` by the
``ENTRY = 16`` int32 phase table returned from ``iod_locality.lookup``.
"""

import numpy as np
import torch

from atom.model_ops.eplb import ExpertSlots, collect_expert_views


def allow_flydsl_relayout(
    *,
    use_triton_decode: bool,
    has_inplace_expert_reader: bool,
    preload_mode: str,
    enable_rapidserve: bool,
) -> bool:
    """Whether AITER may IOD-place a FlyDSL MXFP4 MoE layer's weights.

    Mirrors ATOM#3882's in-place reader guards (Triton decode, explicit
    in-place readers such as mono/SGLang compaction, weight-cache preload, and
    RapidServe). EPLB is not a guard: it moves slots via ``IodExpertSlots``.
    """
    return not (
        use_triton_decode
        or has_inplace_expert_reader
        or preload_mode != "off"
        or enable_rapidserve
    )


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
    """Physical block order of each expert's canonical unit blocks.

    Decodes AITER's ``[E, NC, ENTRY]`` int32 phase table (``iod_locality`` from
    ROCm/aiter#8728) into bijective block permutations for ``weight`` (16 KiB
    granules) and ``scale`` (1 KiB scale units). ``order[e * U + j]`` is the
    physical block holding expert ``e``'s ``j``-th unit in rank-independent
    ``(column, k_block)`` order, ``U`` = blocks per expert. Returns
    ``{data_ptr: (block_bytes, order)}`` for ``weight`` and ``scale``.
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
        result[tensor.data_ptr()] = (width, torch.from_numpy(order).to(tensor.device))
    return result


class IodExpertSlots(ExpertSlots):
    """Expert slots whose IOD-placed tensors gather/scatter by block order."""

    def __init__(self, tensors, blocks):
        super().__init__(tensors)
        # Per tensor: None, or (all physical blocks, order, blocks per expert).
        self.blocks = blocks

    def read(self, slot: int) -> list[torch.Tensor]:
        out = []
        for w, b in zip(self, self.blocks):
            if b is None:
                out.append(w[slot])
                continue
            blocks, order, units = b
            rows = blocks.index_select(0, order[slot * units : (slot + 1) * units])
            out.append(rows.view(w.dtype).view(w.shape[1:]))
        return out

    def write(self, dst: slice, src: list[torch.Tensor]) -> None:
        for w, b, s in zip(self, self.blocks, src, strict=True):
            if b is None:
                w[dst].copy_(s)
                continue
            blocks, order, units = b
            rows = s.contiguous().view(torch.uint8).view(-1, blocks.shape[1])
            blocks.index_copy_(0, order[dst.start * units : dst.stop * units], rows)


def iod_expert_slots(layer, num_local: int, locality) -> IodExpertSlots | None:
    """EPLB slots of ``layer`` if AITER IOD-placed its FlyDSL weights, else None."""
    pairs = [
        (layer.w13_weight, layer.w13_weight_scale),
        (layer.w2_weight, layer.w2_weight_scale),
    ]
    blocks = {}
    for weight, scale in pairs:
        if not locality.is_placed(weight):
            continue
        num_experts = int(weight.shape[0])
        maps = migration_maps(locality, weight, scale)
        for tensor in (weight, scale):
            width, order = maps[tensor.data_ptr()]
            flat = tensor.detach().view(torch.uint8).view(-1, width)
            blocks[tensor.data_ptr()] = (flat, order, order.numel() // num_experts)
    if not blocks:
        return None
    views = collect_expert_views(layer, num_local)
    if not blocks.keys() <= {v.data_ptr() for v in views}:
        raise RuntimeError("EPLB lost an IOD weight or scale view")
    return IodExpertSlots(views, [blocks.get(v.data_ptr()) for v in views])
