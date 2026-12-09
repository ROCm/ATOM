# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU byte oracle for PP MLA gather -> one landing write -> scatter."""

import ctypes

import numpy as np
import pytest
import torch

from atom.kv_transfer.disaggregation.landing_scatter import landing_segments
from atom.kv_transfer.disaggregation.moriio.token_relayout import (
    build_token_relayout_plan,
    destination_token_indices,
    gather_landing_slot,
    token_block_pairs,
)
from atom.kv_transfer.disaggregation.transfer_plan import RegionLayout


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("kept", [0, 1, 4])
def test_pp8_dcp8_landing_preserves_prefix_and_last_stage_drafter(rank, kept):
    block, width = 128, 16
    src_ids = np.random.default_rng(715).permutation(40)[:27].tolist()
    dst_ids = [6, 1, 9, 3]
    src, dst = token_block_pairs(src_ids, dst_ids, kept, 8)
    request = {
        "src_block_ids": src,
        "dst_block_ids": dst,
        "decode_dcp_size": 8,
        "decode_dcp_rank": rank,
        "decode_dcp_interleave": 1,
    }
    fabric_writes = 0
    for pp in range(8):
        # Sparse global layer IDs; five draft layers live on the final stage.
        target_regions = [pp * 3] + (list(range(40, 45)) if pp == 7 else [])
        sources, destinations, regions = {}, {}, []
        for local, target in enumerate(target_regions):
            words = torch.empty((40 * block, 2), dtype=torch.int64)
            words[:, 0] = torch.arange(40 * block)
            words[:, 1] = target + 1
            sources[local] = words.view(torch.uint8).reshape(-1)
            destinations[target] = torch.full(
                (12, block, width), 165, dtype=torch.uint8
            )
            regions.append(
                RegionLayout(
                    local,
                    target,
                    destinations[target].data_ptr(),
                    block * width,
                    block * width,
                )
            )
        plan = build_token_relayout_plan(request, regions, block, source_dcp_size=1)
        indices = torch.from_numpy(plan.source_units)
        for items in plan.pack(4096):
            staging = torch.full((4096,), 99, dtype=torch.uint8)
            used = gather_landing_slot(plan, items, sources, indices, staging)
            assert 0 < used <= staging.numel()
            assert torch.all(staging[used:] == 99)
            landing = staging[:used].clone()  # one contiguous fabric write
            fabric_writes += 1
            for target, row, count, offset in plan.ready_items(items, kept):
                dest = destinations[target]
                ss, dd, nn = landing_segments(
                    np.array([row]),
                    np.array([count]),
                    np.array([landing.data_ptr() + offset]),
                    np.array([dest.data_ptr()]),
                    np.array([block * width]),
                    np.array(dst_ids),
                    block,
                    0,
                )
                for s, d, n in zip(ss.tolist(), dd.tolist(), nn.tolist()):
                    assert landing.data_ptr() <= s < s + n <= landing.data_ptr() + used
                    assert (
                        dest.data_ptr() <= d < d + n <= dest.data_ptr() + dest.numel()
                    )
                    ctypes.memmove(d, s, n)
        for local, target in enumerate(target_regions):
            expected = torch.full_like(destinations[target], 165)
            ordered = sources[local].view(40, block, width)[src_ids].reshape(-1, width)
            owned = ordered[rank::8]
            # Independent logical-token oracle, not plan indices/addresses.
            for token in range(kept * block, owned.shape[0]):
                expected[dst_ids[token // block], token % block] = owned[token]
            assert torch.equal(destinations[target], expected)
    assert (fabric_writes == 0) == (kept == len(dst_ids))


def test_prefix_selection_does_not_select_whole_blocks_by_rank():
    assert token_block_pairs(list(range(27)), [6, 1, 9, 3], 1, 8) == (
        list(range(8, 27)),
        [1, 9, 3],
    )


def test_destination_token_indices_exclude_partial_tail_padding():
    request = {
        "src_block_ids": [5, 1, 6],
        "dst_block_ids": [9, 2],
        "decode_dcp_size": 2,
        "decode_dcp_rank": 1,
        "decode_dcp_interleave": 1,
    }
    plan = build_token_relayout_plan(
        request, [RegionLayout(0, 0, 0, 64, 64)], 4, source_dcp_size=1
    )
    # Six transferred rows leave physical rows 10 and 11 untouched.
    indices = destination_token_indices(plan)
    np.testing.assert_array_equal(indices, [36, 37, 38, 39, 8, 9])
    assert indices.dtype == np.int64
    assert indices.size == plan.source_units.size == 6


@pytest.mark.parametrize("kept,expected", [(1, [20, 21, 22, 23, 36, 37]), (3, [])])
def test_destination_token_indices_use_prefix_trimmed_pages(kept, expected):
    src, dst = token_block_pairs([8, 3, 10, 1, 6], [12, 5, 9], kept, 2)
    request = {
        "src_block_ids": src,
        "dst_block_ids": dst,
        "decode_dcp_size": 2,
        "decode_dcp_rank": 0,
        "decode_dcp_interleave": 1,
    }
    plan = build_token_relayout_plan(
        request, [RegionLayout(0, 0, 0, 64, 64)], 4, source_dcp_size=1
    )
    # The kept page 12 contributes no rows; do not apply its offset again.
    indices = destination_token_indices(plan)
    np.testing.assert_array_equal(indices, expected)
    assert indices.size == plan.source_units.size


@pytest.mark.parametrize("source_dcp,interleave", [(8, 1), (1, 128)])
def test_unsupported_topology_is_rejected_before_gather(source_dcp, interleave):
    request = {
        "decode_dcp_size": 8,
        "decode_dcp_rank": 0,
        "decode_dcp_interleave": interleave,
        "src_block_ids": [1],
        "dst_block_ids": [2],
    }
    with pytest.raises(ValueError):
        build_token_relayout_plan(request, [], 128, source_dcp_size=source_dcp)


def test_mismatched_page_width_is_rejected_before_gather():
    request = {
        "decode_dcp_size": 8,
        "decode_dcp_rank": 0,
        "decode_dcp_interleave": 1,
        "src_block_ids": [1],
        "dst_block_ids": [2],
    }
    with pytest.raises(ValueError, match="equal token rows"):
        build_token_relayout_plan(
            request, [RegionLayout(0, 0, 0, 2048, 1024)], 128, source_dcp_size=1
        )
