# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A DSpark draft window's rings (`draft_window_state`) over MoRIIO fabric.

The connector registers the paged pool's one allocation and reaches nothing
outside it, so the runner puts the rings at that allocation's end; a push then
moves a request's ring as slot regions, with its blocks. The runner's own pool
backing and the real connector, on CPU memory.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter
from test_moriio_fabric import (
    build_worker,
    fabric,
    make_config,
    msgspec_roundtrip,
    packed_desc,
)
from torch import nn

from atom.kv_transfer.disaggregation.page_region import page_region
from atom.kv_transfer.disaggregation.types import KVTransferTensors, PageRegion
from atom.model_engine.kv_block_pool import LocalPoolMemory
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.sub_pool_spec import page_pool, plan_pools
from atom.spec_decode.draft_window import DraftWindow
from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

with atom_without_aiter() as load:
    model_runner = load("atom.model_engine.model_runner")

BLOCK, BLOCKS = 16, 5
PAGE_BYTES = 1280  # a block of the target's pool
# 60 rows a reader takes: a ring of 4 entries.
WINDOW = DraftWindow(window=40, read_page=16, lookahead=4, block_size=BLOCK)


class DraftAttention(nn.Module):
    """A draft attention module as the pool walk sees it."""

    base_attention, use_mla, page_tokens = True, False, 16

    def __init__(self, layer_num):
        super().__init__()
        self.layer_num = layer_num


class Target:
    """The target's builder: one PAGE region, no per-request state."""

    state_owner = None

    def invalidate_pool_rows(self):
        pass

    def sub_pool_specs(self):
        return [page_pool(PAGE_BYTES)]

    def paged_pool_bytes(self, blocks):
        return PAGE_BYTES * blocks

    def allocate_kv_cache_tensors(self, *, blocks, buf):
        self.pages = buf.view(blocks, PAGE_BYTES)
        return {}

    def row_counts(self):
        return {}

    def allocate_per_req_cache(self, entries):
        return {}

    def get_kv_transfer_tensors(self):
        page = page_region(self.pages, semantic_role="kv").region
        # The connector reads the pool's device off the view.
        cuda = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
        return KVTransferTensors(pages=[PageRegion(region=page, view=cuda)])


def draft_pool(*, layers, target_block_size):
    return MhaKvPool(
        layers=layers,
        block_size=target_block_size,
        num_kv_heads=1,
        head_dim=16,
        kv_dtype=torch.bfloat16,
    )


def backed_runner(memory, *, slots, draft=True):
    """A runner past `allocate_kv_cache`, which hands its connector
    ``runner.registered``; ``draft`` False: a rank without the draft's layers."""
    runner = object.__new__(model_runner.ModelRunner)
    runner.config = SimpleNamespace(decode_context_parallel_size=1)
    runner.device = torch.device("cpu")
    runner.block_size = BLOCK
    runner.state_runtime = SimpleNamespace(checkpoint_spec=None)
    runner._kv_pool_memory_provider = memory
    runner.drafter = SimpleNamespace(
        model=nn.ModuleList(DraftAttention(n) for n in (8, 9))
    )
    runner.attn_metadata_builder = Target()
    runner.draft_kv_builder = DraftWindowStateBuilder(
        runner, draft_pool if draft else None, WINDOW, block_size=BLOCK
    )
    runner.attn_metadata_builder.state_owner = runner.draft_kv_builder
    plan = plan_pools(runner._sub_pool_specs(), 1 << 30, slots)
    runner.pool_plan = plan.with_paged_entries(BLOCKS)
    runner._recapture = SimpleNamespace()
    runner._get_num_kv_heads = lambda: 1

    def register(caches, config, tensors, num_blocks):
        runner.registered = tensors

    with (
        mock.patch.object(model_runner, "set_kv_cache_data", register),
        mock.patch.object(model_runner, "kv_cache_bindings", lambda _: ()),
        mock.patch(
            "torch.cuda.memory_stats", lambda: {"allocated_bytes.all.current": 0}
        ),
    ):
        runner.allocate_kv_cache(BLOCKS, barrier=False)
    return runner


@pytest.fixture
def fabric_memory():
    """Builds the connector's pool memory over a CPU tensor."""

    def allocate(nbytes, device):
        pool = torch.zeros(nbytes, dtype=torch.uint8)
        return SimpleNamespace(ptr=pool.data_ptr()), pool

    with mock.patch.object(fabric, "allocate_fabric_buffer", allocate, create=True):
        yield fabric.FabricPoolMemory


def test_the_rings_follow_the_pages_in_the_fabric_allocation(fabric_memory):
    memory = fabric_memory()
    runner = backed_runner(memory, slots=3)
    pool, draft = runner.kv_cache, runner.draft_kv_builder
    pages = PAGE_BYTES * BLOCKS
    # One allocation, for the pages and what sizing reserved for the rings,
    # plus the null entry ahead of them.
    assert memory.pool_range == (pool.data_ptr(), pool.numel())
    assert pool.numel() == (
        runner.pool_plan.total_reserved_bytes + draft.kv_pool.entry_bytes
    )
    # No PAGE offset moved, and every ring lies past the last page.
    assert runner.attn_metadata_builder.pages.data_ptr() == pool.data_ptr()
    regions = draft.slot_regions()
    assert len(regions) == 4
    for region in regions:
        assert region.base_addr >= pool.data_ptr() + pages
        assert region.base_addr + region.total_bytes <= pool.data_ptr() + pool.numel()


def test_memory_of_this_process_keeps_the_rings_apart():
    runner = backed_runner(LocalPoolMemory(), slots=3)
    pool, draft = runner.kv_cache, runner.draft_kv_builder
    assert pool.numel() == PAGE_BYTES * BLOCKS
    assert draft.kv_pool.entries == WINDOW.first_entry(3)
    storage = pool.untyped_storage().data_ptr()
    for _, tensor in draft.kv_pool.region_tensors():
        assert tensor.untyped_storage().data_ptr() != storage


def test_a_rank_without_the_draft_allocates_its_pages_alone(fabric_memory):
    runner = backed_runner(fabric_memory(), slots=3, draft=False)
    assert runner.kv_cache.numel() == PAGE_BYTES * BLOCKS
    assert runner.draft_kv_builder.slot_regions() == []


class Rank:
    """One side of a pair: its pools, and its connector registered on them."""

    def __init__(self, case, role, *, slots):
        kv_transfer_config = {
            "kv_connector": "moriio",
            "moriio_backend": "fabric",
            "moriio_mode": "write",
            "kv_role": role,
        }
        self.conn, self.wrapper = build_worker(
            case,
            make_config(kv_transfer_config, tensor_parallel_size=1),
            # Descriptors of its own: a peer's must differ.
            reg_buf=lambda *_: packed_desc(role.encode().ljust(64, b"\1")),
        )
        self.runner = backed_runner(self.conn.kv_pool_memory(None, 0), slots=slots)
        self.pages = self.runner.attn_metadata_builder.pages
        self.conn.register_kv_caches({}, self.runner.registered)

    def ring(self, slot):
        return torch.cat(self.runner.draft_kv_builder.state_entry_views(slot))


def test_a_push_moves_the_requests_ring_with_its_blocks(fabric_memory):
    case = unittest.TestCase()
    prefill = Rank(case, "kv_producer", slots=3)
    decode = Rank(case, "kv_consumer", slots=2)
    prefill.runner.kv_cache.random_(1, 256)

    def write(sizes, local_offsets, remote_offsets, session):
        src, dst = prefill.runner.kv_cache, decode.runner.kv_cache
        for n, lo, ro in zip(sizes, local_offsets, remote_offsets, strict=True):
            dst[ro : ro + n] = src[lo : lo + n]
        return SimpleNamespace(Succeeded=lambda: True, Failed=lambda: False)

    prefill.wrapper.write_remote_data_status.side_effect = write
    prefill.conn.remote_moriio_metadata["decode"] = msgspec_roundtrip(
        decode.conn.started_meta
    )
    request = {
        "transfer_id": 9,
        "src_block_ids": [1, 3],
        "dst_block_ids": [4, 0],
        "src_slot_index": 2,
        "dst_slot_index": 1,
        "decode_tp_size": 1,
    }
    with mock.patch("torch.cuda.device"):
        prefill.conn._write_blocks(request, "decode")
    prefill.wrapper.write_remote_data_status.assert_called_once()
    assert torch.equal(decode.ring(1), prefill.ring(2))
    assert torch.equal(decode.pages[[4, 0]], prefill.pages[[1, 3]])
    # Nothing else was written: not the other ring, nor the null entry.
    written = decode.ring(1).numel() + 2 * PAGE_BYTES
    assert int(decode.runner.kv_cache.count_nonzero()) == written
    # A request that names no ring slot is not pushed without it.
    with pytest.raises(ValueError, match="slot"), mock.patch("torch.cuda.device"):
        prefill.conn._write_blocks({**request, "src_slot_index": -1}, "decode")
    case.doCleanups()
