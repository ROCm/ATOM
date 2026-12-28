# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from atom.kv_transfer.disaggregation.index_staging import (
    gather_dcp_fp4_index_pages,
    gather_dcp_preshuffled_index_pages,
    prepare_dcp_index_gather_indices,
)
from atom.kv_transfer.disaggregation.sharded_transfer import build_dcp_shard_plan
from atom.model_ops.sparse_indexer_fp4 import fp4_index_row_byte_offsets


@pytest.mark.parametrize("index_head_dim", [128, 256])
def test_preshuffled_index_gather_reorganizes_pages_and_zeros_tail(index_head_dim):
    scheduler_block_size = 64
    source_page_size = 4
    block_ratio = scheduler_block_size // source_page_size
    token_tiles = scheduler_block_size // 16
    aligned_index_dim = ((index_head_dim + 4 + 15) // 16) * 16
    num_source_blocks = 5
    page_bytes = scheduler_block_size * aligned_index_dim
    staging_pages = 256

    source_pages = torch.zeros(num_source_blocks, page_bytes, dtype=torch.uint8)
    source_keys = source_pages[:, : scheduler_block_size * index_head_dim].view(
        num_source_blocks, token_tiles, index_head_dim // 16, 16, 16
    )
    source_scales = source_pages[
        :,
        scheduler_block_size
        * index_head_dim : scheduler_block_size
        * (index_head_dim + 4),
    ].view(torch.float32)
    for block_id in range(num_source_blocks):
        for token in range(scheduler_block_size):
            token_tile = token // 16
            token_in_tile = token % 16
            for dim in range(index_head_dim):
                source_keys[
                    block_id, token_tile, dim // 16, token_in_tile, dim % 16
                ] = (block_id * 37 + token * 11 + dim) % 251
            source_scales[block_id, token] = block_id * 1000 + token
    source = source_pages.view(
        num_source_blocks * block_ratio,
        source_page_size,
        aligned_index_dim,
    )

    src_block_ids = [2, 0, 4, 1, 3]
    dcp_size, dcp_rank = 4, 3
    plan = build_dcp_shard_plan(
        src_block_ids,
        block_size=scheduler_block_size,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )
    indices = prepare_dcp_index_gather_indices(plan, torch.device("cpu"))
    staging = torch.full(
        (staging_pages, page_bytes),
        0xFF,
        dtype=torch.uint8,
    )

    pages = gather_dcp_preshuffled_index_pages(
        source,
        staging,
        indices,
        index_head_dim,
        scheduler_block_size,
        block_ratio,
    )

    output_keys = staging[
        : plan.dst_pages, : scheduler_block_size * index_head_dim
    ].view(plan.dst_pages, token_tiles, index_head_dim // 16, 16, 16)
    output_scales = staging[
        : plan.dst_pages,
        scheduler_block_size
        * index_head_dim : scheduler_block_size
        * (index_head_dim + 4),
    ].view(torch.float32)
    for local_token in range(plan.dst_pages * scheduler_block_size):
        dst_page, dst_token = divmod(local_token, scheduler_block_size)
        global_token = local_token * dcp_size + dcp_rank
        src_ordinal, src_token = divmod(global_token, scheduler_block_size)
        valid = src_ordinal < len(src_block_ids)
        dst_tile = dst_token // 16
        dst_in_tile = dst_token % 16
        for dim in range(index_head_dim):
            actual = output_keys[
                dst_page, dst_tile, dim // 16, dst_in_tile, dim % 16
            ].item()
            expected = (
                (src_block_ids[src_ordinal] * 37 + src_token * 11 + dim) % 251
                if valid
                else 0
            )
            assert actual == expected
        expected_scale = src_block_ids[src_ordinal] * 1000 + src_token if valid else 0
        assert output_scales[dst_page, dst_token].item() == expected_scale

    payload_bytes = scheduler_block_size * (index_head_dim + 4)
    assert pages == plan.dst_pages
    assert not staging[: plan.dst_pages, payload_bytes:].any()
    assert (staging[plan.dst_pages :] == 0xFF).all()


def test_preshuffled_index_gather_rejects_narrow_staging_slot():
    plan = build_dcp_shard_plan(
        [0, 1, 2, 3],
        block_size=16,
        dcp_size=2,
        dcp_rank=0,
    )
    indices = prepare_dcp_index_gather_indices(plan, torch.device("cpu"))
    source = torch.zeros(16, 1, 144, dtype=torch.uint8)
    staging = torch.zeros(plan.dst_pages, 16 * 128, dtype=torch.uint8)
    with pytest.raises(ValueError, match="bytes wide"):
        gather_dcp_preshuffled_index_pages(source, staging, indices, 128, 16, 16)


# One FP4 index block of GLM-5.x's 128-dim indexer: 64 rows of 64 packed E2M1
# bytes, and 64 rows of four e8m0 exponents.
_FP4_ROWS = 64
_FP4_DATA_BYTES = 4096
_FP4_SCALE_BYTES = 256


def _fp4_block_rows(data_block, scale_block, layout):
    """A block's per-row data and scale bytes, read off each layout's own shape.

    Independent of `fp4_index_row_byte_offsets`: PRESHUFFLE data is
    `(k_tiles, 4, rows, 16)` and its scale `(k_tiles, 4, rows)` with logical
    row `r` at `(r % 16) * 4 + r // 16`; MFMA data is `(4, rows, 16)` and its
    scale `(chunk % 2, row % 32, chunk // 2, row // 32)`.
    """
    rows = torch.arange(_FP4_ROWS)
    if layout == "preshuffle":
        data = data_block.view(1, 4, _FP4_ROWS, 16).permute(2, 0, 1, 3)
        scale = scale_block.view(1, 4, _FP4_ROWS)[:, :, (rows % 16) * 4 + rows // 16]
        scale = scale.permute(2, 0, 1)
    else:
        data = data_block.view(4, _FP4_ROWS, 16).permute(1, 0, 2)
        scale = scale_block.view(2, 32, 2, 2)[:, rows % 32, :, rows // 32]
    return data.reshape(_FP4_ROWS, -1), scale.reshape(_FP4_ROWS, -1)


@pytest.mark.parametrize("layout", ["preshuffle", "mfma"])
def test_fp4_row_byte_offsets_partition_each_block(layout):
    """Every byte of a block belongs to exactly one row, so a gather that
    writes every row of a page leaves no stale byte behind."""
    for table, block_bytes in zip(
        fp4_index_row_byte_offsets(128, layout=layout),
        (_FP4_DATA_BYTES, _FP4_SCALE_BYTES),
    ):
        assert table.shape[0] == _FP4_ROWS
        assert torch.equal(table.flatten().sort().values, torch.arange(block_bytes))


@pytest.mark.parametrize("layout", ["preshuffle", "mfma"])
def test_fp4_index_gather_lands_each_dcp_rank_shard_byte_exact(layout):
    """An unsharded producer's FP4 data and e8m0 planes, gathered for each rank
    of a DCP4 (interleave 1) consumer, are exactly that rank's shard: local
    row `j` holds global token `j * 4 + rank`, with its own scales, and rows
    past the prompt are zero."""
    dcp_size = 4
    generator = torch.Generator().manual_seed(0)
    num_blocks = 7
    data = torch.randint(
        0, 256, (num_blocks, _FP4_DATA_BYTES), dtype=torch.uint8, generator=generator
    )
    scale = torch.randint(
        0, 256, (num_blocks, _FP4_SCALE_BYTES), dtype=torch.uint8, generator=generator
    )
    # Pool tensors as `MlaKvPool.region_tensors` hands them: a block a row.
    if layout == "preshuffle":
        data_plane = data.view(num_blocks, 1, 4, _FP4_ROWS, 16)
        scale_plane = scale.view(num_blocks, 1, 4, _FP4_ROWS)
    else:
        data_plane = data.view(num_blocks, 4, _FP4_ROWS, 16)
        scale_plane = scale.view(num_blocks, 2, 32, 4)
    data_rows, scale_rows = fp4_index_row_byte_offsets(128, layout=layout)
    # Five prompt blocks, so ranks own 2 pages each and the second is partial.
    src_block_ids = [4, 0, 6, 2, 5]

    for dcp_rank in range(dcp_size):
        plan = build_dcp_shard_plan(
            src_block_ids, block_size=_FP4_ROWS, dcp_size=dcp_size, dcp_rank=dcp_rank
        )
        indices = prepare_dcp_index_gather_indices(plan, torch.device("cpu"))
        # The slot is sized for the data plane; scale pages pack at their own
        # 256-byte stride from its start, as the staged RDMA reads them.
        staging = torch.full((256, _FP4_DATA_BYTES), 0xAB, dtype=torch.uint8)
        got = {}
        for name, plane, table, block_bytes in (
            ("data", data_plane, data_rows, _FP4_DATA_BYTES),
            ("scale", scale_plane, scale_rows, _FP4_SCALE_BYTES),
        ):
            staging.fill_(0xAB)
            pages = gather_dcp_fp4_index_pages(plane, staging, indices, table)
            assert pages == plan.dst_pages == 2
            flat = staging.view(-1)
            got[name] = flat[: pages * block_bytes].view(pages, block_bytes).clone()
            assert (flat[pages * block_bytes :] == 0xAB).all()

        for page in range(plan.dst_pages):
            got_data, got_scale = _fp4_block_rows(
                got["data"][page], got["scale"][page], layout
            )
            for row in range(_FP4_ROWS):
                global_token = (page * _FP4_ROWS + row) * dcp_size + dcp_rank
                ordinal, src_row = divmod(global_token, _FP4_ROWS)
                if ordinal >= len(src_block_ids):
                    assert not got_data[row].any() and not got_scale[row].any()
                    continue
                src = src_block_ids[ordinal]
                want_data, want_scale = _fp4_block_rows(data[src], scale[src], layout)
                assert torch.equal(got_data[row], want_data[src_row])
                assert torch.equal(got_scale[row], want_scale[src_row])


def test_fp4_index_gather_rejects_a_table_of_another_plane():
    plan = build_dcp_shard_plan([0], block_size=_FP4_ROWS, dcp_size=4, dcp_rank=0)
    indices = prepare_dcp_index_gather_indices(plan, torch.device("cpu"))
    data_rows, _ = fp4_index_row_byte_offsets(128)
    scale_plane = torch.zeros(1, 1, 4, _FP4_ROWS, dtype=torch.uint8)
    staging = torch.zeros(4, _FP4_DATA_BYTES, dtype=torch.uint8)
    with pytest.raises(ValueError, match="source block holds 256"):
        gather_dcp_fp4_index_pages(scale_plane, staging, indices, data_rows)
