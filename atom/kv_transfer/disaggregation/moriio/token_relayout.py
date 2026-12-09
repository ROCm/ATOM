# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MLA token-row preparation for MoRIIO's existing PP WRITE protocol.

The connector owns region/layer matching, landing credits, write completion,
and RELEASE. These helpers only select a suffix, plan its bytes and fill a
caller-owned staging slot. Recurrent state stays on the SLOT transfer path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from atom.kv_transfer.disaggregation.gather import gather_units
from atom.kv_transfer.disaggregation.transfer_plan import (
    RegionLayout,
    TransferPlan,
    TransferTopology,
    build_transfer_plan,
)


def token_block_pairs(
    source: Sequence[int], destination: Sequence[int], kept: int, dcp_size: int
) -> tuple[list[int], list[int]]:
    """Keep all source rows after a decode-local cached-page prefix.

    A local DCP PAGE covers ``dcp_size`` whole non-DCP source PAGEs.
    Selecting ``source[rank::dcp_size]`` would lose the other token rows;
    ownership within this suffix is selected later by the shared planner.
    """
    if dcp_size < 1 or not 0 <= kept <= len(destination):
        raise ValueError("Invalid DCP size or decode prefix-page count")
    return list(source[kept * dcp_size :]), list(destination[kept:])


def build_token_relayout_plan(
    request: Mapping,
    regions: Sequence[RegionLayout],
    block_size: int,
    *,
    source_dcp_size: int,
) -> TransferPlan:
    """Plan one PP stage's MLA regions into an interleave-one DCP rank.

    The request's block lists already omit the kept prefix. Region indices
    are the connector's explicit layer map, including last-stage drafter
    layers; never infer that map from PP rank or layer count.
    """
    if source_dcp_size != 1:
        raise ValueError("Token relayout requires a non-DCP producer")
    topology = TransferTopology(
        target_dcp=int(request["decode_dcp_size"]),
        target_dcp_rank=int(request["decode_dcp_rank"]),
        interleave=int(request["decode_dcp_interleave"]),
    )
    if topology.target_dcp <= 1 or topology.interleave != 1:
        raise ValueError("Token relayout requires DCP decode with interleave_size=1")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    for region in regions:
        if (
            region.source_page_bytes != region.target_page_bytes
            or region.source_page_bytes <= 0
            or region.source_page_bytes % block_size
        ):
            raise ValueError(
                "MLA source and destination pages must hold equal token rows"
            )
    return build_transfer_plan(
        topology,
        regions,
        request["src_block_ids"],
        request["dst_block_ids"],
        block_size,
    )


def destination_token_indices(plan: TransferPlan) -> np.ndarray:
    """Destination rows paired with ``source_units``, excluding tail padding.

    The plan's pages already omit the cached prefix, so row zero starts at
    the first remaining destination page.
    """
    rows = np.arange(plan.source_units.size, dtype=np.int64)
    block_size = plan.units_per_page
    return plan.destination_pages[rows // block_size] * block_size + rows % block_size


def gather_landing_slot(
    plan: TransferPlan,
    items: Sequence[tuple[int, int, int, int]],
    source_regions: Mapping[int, torch.Tensor],
    source_indices: torch.Tensor,
    staging: torch.Tensor,
) -> int:
    """Fill one ``plan.pack(slot_bytes)`` slot and return its written length.

    Indices are ``plan.source_units`` copied once to the producer device.
    Sources/staging are contiguous byte views. The caller owns their lifetime,
    the transfer stream and the write-complete/READY/credit protocol.
    """
    if (
        staging.dtype != torch.uint8
        or staging.ndim != 1
        or not staging.is_contiguous()
        or source_indices.dtype != torch.int64
        or source_indices.ndim != 1
        or source_indices.numel() != plan.source_units.size
        or source_indices.device != staging.device
    ):
        raise ValueError("Invalid token indices or staging byte buffer")
    spans = []
    end = 0
    for pos, start, stop, offset in items:
        region = plan.regions[pos]
        source = source_regions[region.source_region]
        size = (stop - start) * region.gather.unit_bytes
        if (
            not 0 <= start < stop <= source_indices.numel()
            or offset != end
            or size > staging.numel() - offset
            or source.dtype != torch.uint8
            or not source.is_contiguous()
            or source.device != staging.device
        ):
            raise ValueError("Invalid packed token-row slot")
        spans.append((region, source, start, stop, offset, size))
        end += size
    for region, source, start, stop, offset, size in spans:
        gather_units(
            source,
            source_indices[start:stop],
            staging[offset : offset + size],
            region.gather,
        )
    return end
