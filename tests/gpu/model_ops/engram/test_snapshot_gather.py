# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`engram_snapshot`'s gather (an inline `EngramStaging.start`): the rows it
reads in the snapshot's own launch are, bit for bit, the UVA gather's from the
row ids the launch otherwise hashes, and both are the tables' rows -- at every
TP share of V4.1-Flash's 24 hash heads (shares inside and across its n-gram
orders), bf16 and FP8 tables, padding rows and a device live count."""

import pytest
import torch

from atom.model_ops.engram.device.hashing import EngramHashTables, engram_snapshot
from atom.model_ops.engram.device.uva import UvaGather
from atom.model_ops.engram.tables import HostEmbeddingTable
from gpu.model_ops.engram.test_overlap import make_batch
from tests.model_ops.engram.test_hash_bounds import build, tiny_config

# V4.1-Flash's hash heads (3 n-gram orders of 8) and row width
CONFIG = tiny_config(max_ngram_size=4, n_heads=8, head_dim=256)
QUANT_BLOCK = 128
UNWRITTEN = 7.0


def _tables(mapping, head_start, local_heads, fp8):
    """Each layer's host table, its rows of heads ``head_start`` onwards
    page-locked as a TP rank's shard."""
    config = mapping.config
    generator = torch.Generator().manual_seed(head_start)
    tables = []
    for layer, rows in zip(config.layer_ids, config.num_embeddings):
        values = torch.randn(rows, config.head_dim, generator=generator)
        scale = None
        if fp8:
            values = values.to(torch.float8_e4m3fn)
            codes = torch.randint(
                120, 135, (rows, config.head_dim // QUANT_BLOCK), generator=generator
            )
            scale = codes.to(torch.uint8).view(torch.float8_e8m0fnu)
        else:
            values = values.to(torch.bfloat16)
        table = HostEmbeddingTable(values, rows, config.head_dim, scale)
        offsets = mapping.head_offsets[layer]
        sizes = mapping.head_vocab_sizes[layer]
        last = head_start + local_heads - 1
        assert table.enable_uva(
            int(offsets[head_start]), int(offsets[last] + sizes[last])
        )
        tables.append(table)
    return tables


def _table_rows(tables, row_ids, head_start, local_heads):
    """What the gathers must read: each layer's rows ``row_ids`` names for the
    shard's heads, as the host gather reads them (`HostEmbeddingTable.gather`,
    the reference), zeros for a padding row (-1)."""
    out = []
    for table, ids in zip(tables, row_ids.cpu()):
        ids = ids[:, head_start : head_start + local_heads]
        rows = table.gather(ids.clamp(min=0).numpy())
        out.append(torch.where((ids >= 0)[..., None], rows, 0.0))
    return torch.stack(out).to(torch.bfloat16)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "tp_size, rank", [(1, 0), (2, 1), (4, 1), (4, 3), (8, 0), (8, 5), (8, 7)]
)
@pytest.mark.parametrize(
    "lengths, live", [([1, 6, 3], None), ([6] * 8, 45), ([129, 3, 1], None)]
)
def test_the_snapshot_gathers_the_rows_its_row_ids_name(
    fp8, tp_size, rank, lengths, live
):
    mapping = build(CONFIG)
    device = torch.device("cuda")
    total = CONFIG.num_hash_heads
    local_heads = total // tp_size
    head_start = rank * local_heads
    layers = list(CONFIG.layer_ids)
    hash_tables = EngramHashTables.from_mapping(mapping, device)
    tables = _tables(mapping, head_start, local_heads, fp8)
    try:
        gather = UvaGather(
            dict(zip(layers, tables)),
            device,
            head_start=head_start,
            local_heads=local_heads,
            total_heads=total,
        )
        batch, *_ = make_batch(mapping, lengths, seed=tp_size + rank)
        num_rows = sum(lengths) + 5
        live_count = (
            None if live is None else torch.tensor([live], dtype=torch.int32).cuda()
        )
        shape = (len(layers), num_rows, local_heads, CONFIG.head_dim)

        snapshot = torch.empty(num_rows, hash_tables.ngram, dtype=torch.int64).cuda()
        row_ids = torch.empty(len(layers), num_rows, total, dtype=torch.int64).cuda()
        engram_snapshot(
            hash_tables, batch, snapshot, live=live_count, row_ids=(layers, row_ids)
        )
        expected = torch.full(shape, UNWRITTEN, dtype=torch.bfloat16).cuda()
        gather(row_ids, expected)

        # rows past the step's in the buffer: none is written
        values = torch.full(
            (len(layers), num_rows + 3, local_heads, CONFIG.head_dim),
            UNWRITTEN,
            dtype=torch.bfloat16,
        ).cuda()
        gathered_snapshot = torch.empty_like(snapshot)
        engram_snapshot(
            hash_tables,
            batch,
            gathered_snapshot,
            live=live_count,
            gather=(gather, values[:, :num_rows]),
        )
        torch.cuda.synchronize()
        assert torch.equal(gathered_snapshot, snapshot)
        assert torch.equal(values[:, :num_rows], expected)
        assert torch.all(values[:, num_rows:] == UNWRITTEN)
        assert torch.equal(
            expected.cpu(), _table_rows(tables, row_ids, head_start, local_heads)
        )
        # the case holds padding rows, whose reads are zeros
        num_live = sum(lengths) if live is None else live
        assert torch.all(row_ids[:, num_live:] == -1)
    finally:
        for table in tables:
            table.disable_uva()


def test_a_snapshot_hashes_the_row_ids_or_gathers_the_rows():
    mapping = build(CONFIG)
    device = torch.device("cuda")
    hash_tables = EngramHashTables.from_mapping(mapping, device)
    tables = _tables(mapping, 0, CONFIG.num_hash_heads, fp8=False)
    layers = list(CONFIG.layer_ids)
    try:
        gather = UvaGather(
            dict(zip(layers, tables)),
            device,
            head_start=0,
            local_heads=CONFIG.num_hash_heads,
            total_heads=CONFIG.num_hash_heads,
        )
        batch, *_ = make_batch(mapping, [2, 3], seed=1)
        snapshot = torch.empty(5, hash_tables.ngram, dtype=torch.int64).cuda()
        row_ids = torch.empty(2, 5, CONFIG.num_hash_heads, dtype=torch.int64).cuda()
        values = torch.empty(2, 5, CONFIG.num_hash_heads, CONFIG.head_dim).cuda()
        with pytest.raises(ValueError, match="hashes the row ids or gathers"):
            engram_snapshot(
                hash_tables,
                batch,
                snapshot,
                row_ids=(layers, row_ids),
                gather=(gather, values.bfloat16()),
            )
        # its buffer checked as the UVA gather's (`UvaGather.check_out`, whose
        # refusals test_uva_gather_refusals covers)
        with pytest.raises(ValueError, match="engram UVA output is"):
            engram_snapshot(
                hash_tables,
                batch,
                snapshot,
                gather=(gather, values[:, :4].bfloat16()),
            )
    finally:
        for table in tables:
            table.disable_uva()
