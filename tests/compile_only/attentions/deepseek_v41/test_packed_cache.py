# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native row bytes of the V4.1 pool geometry, without a GPU; the QAT round
trips and bounded paged index reads are in
tests/gpu/attentions/deepseek_v41/test_packed_cache.py."""

from dataclasses import replace

import pytest

from atom.model_ops.attentions.deepseek_v41 import prefill_tile
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry


def test_native_byte_accounting():
    geo = V41PoolGeometry(
        40,
        ((2, 2), (8, 2), (14, 2), (20, 1)),
        32,
        128,
        512,
        128,
        kv_dtype="fp4",
    )
    bf16 = replace(geo, kv_dtype="bf16")
    assert (geo.main_row_bytes, geo.index_row_bytes, geo.window_row_bytes) == (
        288,
        132,  # 128 B of data, one fp32 scale
        528,
    )
    # The index rows are a region apart, so only the main share of them is a
    # page field. `packed` is the main and window planes' alone -- the index
    # plane has one format, so it weighs the same on both sides here.
    assert sum(f.bytes_per_entry for f in geo.page_fields) == 32 * 720
    # 2.5 index rows per token -- three ratio-2 owners and one ratio-1.
    assert geo.paged_bytes == 32 * (720 + 2.5 * 132)
    assert (
        sum(f.bytes_per_entry for f in geo.state_fields if f.name.startswith("window"))
        == 40 * 128 * 528
    )
    assert geo.page_bytes < bf16.page_bytes / 2
    assert geo.state_bytes < bf16.state_bytes * 0.52
    assert geo.layout_id != bf16.layout_id
    # A ratio-2 owner halves the PAGE, so the block bound is a statement about
    # twice it: 16 tokens leave that owner 8 rows, which no block id names --
    # at this geometry's 16-row blocks. Declaring 8-row ones makes the same
    # PAGE legal, which is what says the gate is about the block and not the
    # PAGE.
    with pytest.raises(ValueError, match="16-row blocks"):
        replace(geo, block_size=16)
    replace(geo, block_size=16, index_block_rows=8)


@pytest.mark.parametrize(
    "arch,seqs,tile",
    [
        ("gfx1250", 1, 384),
        ("gfx1250", 16, 384),
        ("gfx1250", 17, 32),
        ("gfx950", 1, 32),
        ("gfx942", 16, 32),
    ],
)
def test_prefill_query_tile_by_arch_and_concurrency(monkeypatch, arch, seqs, tile):
    monkeypatch.setattr(prefill_tile, "_is_gfx1250", lambda: arch == "gfx1250")
    assert prefill_tile._prefill_query_tile(seqs) == tile
