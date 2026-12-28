# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_DSPARK_BLOCK_WINDOW`: the MLA DSpark block reads the last tokens of
each request's context. The proposer's own block tail on CPU, with Triton's
index generator and AITER's planner replaced by their definitions."""

import sys
import types
from itertools import pairwise

import pytest
import torch
from aiter_stub import atom_without_aiter

BLOCK, T = 16, 7


def _generate(block_tables, out, indptr, block_size, max_ctx_len):
    """`kv_indices_generate_kernel`: page id * block_size + offset, cut at
    each request's length, over the pages `max_ctx_len` spans."""
    cols = min(block_tables.shape[1], (max_ctx_len + block_size - 1) // block_size)
    for row in range(block_tables.shape[0]):
        start, end = indptr[row].item(), indptr[row + 1].item()
        ids = block_tables[row, :cols, None] * block_size + torch.arange(block_size)
        assert ids.numel() >= end - start, "the tile bound cuts a request"
        out[start:end] = ids.view(-1)[: end - start]


@pytest.fixture
def tail(monkeypatch):
    """`tail(window, anchors, scheduled, dcp=(size, rank))` -> the block's CSR
    rows, slots and metadata."""
    with atom_without_aiter() as load:
        module = load("atom.spec_decode.dspark_proposer")
        backend = types.ModuleType("atom.model_ops.attentions.aiter_mla")
        plans = []
        backend.get_mla_metadata_v1 = lambda *a, **k: plans.append((a, k))
        monkeypatch.setitem(sys.modules, backend.__name__, backend)
        monkeypatch.setattr(module, "kv_indices_generate_triton", _generate)

        def run(window, anchors, scheduled, dcp=(1, 0), width=40, steps=1):
            monkeypatch.setenv("ATOM_DSPARK_BLOCK_WINDOW", str(window))
            p = module.DSparkProposer.__new__(module.DSparkProposer)
            p.dcp_world_size, p.dcp_rank = dcp
            p.device, p.mtp_k = "cpu", T
            p.config = types.SimpleNamespace(max_num_seqs=12, max_model_len=8192)
            p.runner = types.SimpleNamespace(block_size=BLOCK)
            p.model = types.SimpleNamespace(
                block_attention_is_mla=True, kv_pool_spec=None
            )
            monkeypatch.setattr(
                module.DSparkProposer, "draft_tokens_per_seq", T, raising=False
            )
            p._init_draft_block_buffers()
            p._blk_padded_heads, p._blk_split_kwargs = 96, {}
            names = ("work_meta_data", "work_info_set", "work_indptr")
            names += ("reduce_indptr", "reduce_final_map", "reduce_partial_map")
            p._init_block_persistent_buffers = lambda *a: dict.fromkeys(names)
            n = len(anchors)
            gen = torch.Generator().manual_seed(n)
            table = (torch.randperm(4000, generator=gen)[: n * width] + 1).view(n, -1)
            table = table.to(torch.int32)
            kept = table.clone()
            seen = []
            for _ in range(steps):
                md = types.SimpleNamespace()
                pos = torch.tensor(anchors)
                slots = p._blk_slots[: n * T].view(n, T)
                p._pooled_block_tail(
                    md,
                    pos,
                    pos.view(-1, 1) + p._blk_offsets,
                    table,
                    slots,
                    torch.bfloat16,
                    scheduled_bs=scheduled,
                    max_seqlen_k=max(anchors) + 1 + T,
                )
                ptr = md.kv_indptr.tolist()
                rows = [md.kv_indices[a:b].tolist() for a, b in pairwise(ptr)]
                seen.append((md.block_tables.data_ptr(), md.block_tables.shape))
            assert torch.equal(table, kept), "the target's table is given back"
            assert len(set(seen)) == 1, "a recording holds one buffer and shape"
            return rows, slots.tolist(), md, plans[-1][0][1].tolist()

        yield run


@pytest.mark.parametrize("dcp", [(1, 0), (8, 0), (8, 7)])
def test_window_reads_the_tail_and_writes_the_same_slots(tail, dcp):
    size = dcp[0]
    anchors = [3, 130 * size, 600 * size, 617 * size, 0]
    full, slots, _, _ = tail(0, anchors, 4, dcp)
    rows, cut_slots, md, planned = tail(64 * size, anchors, 4, dcp, steps=2)
    assert cut_slots == slots
    for got, want in zip(rows, full):
        assert got == want[len(want) - len(got) :]
        assert min(len(want), 64) <= len(got) <= 64 + BLOCK + 1
    assert sum(map(len, rows)) < sum(map(len, full))
    # the lengths the planner and a `seq_lens` kernel read are the cut ones
    lens = [len(r) for r in rows]
    assert md.context_lens.tolist() == lens
    assert planned == [sum(lens[:i]) for i in range(len(lens) + 1)]


def test_window_wider_than_the_table_changes_nothing(tail):
    full = tail(0, [500, 20], 2)
    wide = tail(100_000, [500, 20], 2)
    assert wide[0] == full[0] and wide[1] == full[1]
