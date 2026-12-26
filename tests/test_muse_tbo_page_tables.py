# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU unit test ensuring TBO micro-batches use disjoint Muse page/slot buffers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def aa():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.aiter_attention")


def test_muse_expand_pages_isolates_tbo_ubatch_buffers(aa, monkeypatch):
    def fake_expand(grid):
        def _run(
            blocks,
            out,
            out_swa,
            smap,
            rows,
            cols,
            _bs,
            _os,
            _ss,
            *,
            RATIO,
            HAS_SWA,
            BLOCK,
            num_warps,
        ):
            for r in range(rows):
                for c in range(cols):
                    b = int(blocks[r, c].item())
                    for k in range(RATIO):
                        out[r, c * RATIO + k] = b * RATIO + k
                        if HAS_SWA:
                            p = int(smap[b].item())
                            out_swa[r, c * RATIO + k] = p * RATIO + k if p >= 0 else -1

        return _run

    def fake_slot(grid):
        def _run(slot, buf, smap, n, block_size, *, BLOCK, num_warps):
            for i in range(n):
                s = int(slot[i].item())
                b, off = divmod(s, block_size)
                buf[i] = int(smap[b].item()) * block_size + off

        return _run

    class _KernelProxy:
        def __init__(self, fn):
            self._fn = fn

        def __getitem__(self, grid):
            return self._fn(grid)

    monkeypatch.setattr(aa, "_muse_expand_pages_kernel", _KernelProxy(fake_expand))
    monkeypatch.setattr(aa, "_swa_slot_mapping_kernel", _KernelProxy(fake_slot))

    builder = object.__new__(aa.AiterAttentionMetadataBuilder)
    builder.block_ratio = 2
    builder.device = torch.device("cpu")
    builder._muse_page_tables = torch.zeros((4, 8), dtype=torch.int32)
    builder._muse_page_tables_swa = torch.zeros((4, 8), dtype=torch.int32)
    builder._swa_map = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
    builder._swa_slots = None
    builder.model_runner = SimpleNamespace(
        block_size=64,
        forward_vars={
            "slot_mapping": SimpleNamespace(gpu=torch.zeros(16, dtype=torch.int64))
        },
    )

    meta_full = SimpleNamespace(
        block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
        slot_mapping=torch.tensor([65, 130], dtype=torch.int64),
    )
    meta_ub0 = SimpleNamespace(
        block_tables=torch.tensor([[3, 4]], dtype=torch.int32),
        slot_mapping=torch.tensor([193, 258], dtype=torch.int64),
    )
    meta_ub1 = SimpleNamespace(
        block_tables=torch.tensor([[5, 0]], dtype=torch.int32),
        slot_mapping=torch.tensor([321, 2], dtype=torch.int64),
    )

    builder._muse_expand_pages(meta_full)
    builder._muse_expand_pages(meta_ub0, "ub0_")
    builder._muse_expand_pages(meta_ub1, "ub1_")

    # Full batch keeps the original persistent buffers; ub0_ and ub1_ do not overwrite each other.
    assert meta_full.page_tables.data_ptr() == builder._muse_page_tables.data_ptr()
    assert (
        meta_full.page_tables_swa.data_ptr() == builder._muse_page_tables_swa.data_ptr()
    )
    assert meta_ub0.page_tables.data_ptr() != meta_ub1.page_tables.data_ptr()
    assert meta_ub0.page_tables.data_ptr() != meta_full.page_tables.data_ptr()
    assert meta_ub0.page_tables_swa.data_ptr() != meta_ub1.page_tables_swa.data_ptr()
    assert meta_ub0.slot_mapping_swa.data_ptr() != meta_ub1.slot_mapping_swa.data_ptr()

    assert meta_full.page_tables[0, :4].tolist() == [2, 3, 4, 5]
    assert meta_ub0.page_tables[0, :4].tolist() == [6, 7, 8, 9]
    assert meta_ub1.page_tables[0, :4].tolist() == [10, 11, 0, 1]

    assert meta_full.page_tables_swa[0, :4].tolist() == [22, 23, 24, 25]
    assert meta_ub0.page_tables_swa[0, :4].tolist() == [26, 27, 28, 29]
    assert meta_ub1.page_tables_swa[0, :4].tolist() == [30, 31, 20, 21]

    assert meta_full.slot_mapping_swa.tolist() == [11 * 64 + 1, 12 * 64 + 2]
    assert meta_ub0.slot_mapping_swa.tolist() == [13 * 64 + 1, 14 * 64 + 2]
    assert meta_ub1.slot_mapping_swa.tolist() == [15 * 64 + 1, 10 * 64 + 2]
