# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A DSpark draft window's rings in the runner's one paged allocation.

MoRI-IO's FABRIC registers the allocation the paged pool lives in whole, as one
descriptor, and reaches nothing outside it; UMBP adopts its arena whole too.
Where a transport registers the allocation whole -- the pool a connector
allocates for its peer to map (`KVConnectorFactory.allocate_kv_pool`), or a
provider's that has to be one allocation (`KVPoolMemory.single_allocation`) --
`ModelRunner._carve_paged_pool` sizes it for the rings as well, past every PAGE
region, and `_allocate_per_req_state` hands that region to
`DraftWindowStateBuilder.allocate_per_req_cache`.

- The rings come out of the allocation's tail: zeroed, clear of every PAGE
  region, which stays where it was; sizing charged them once.
- Memory this process owns keeps them apart, the allocation what it always
  was; without the window nothing changes either.
- A PP stage without the draft gets nothing.
- MiniMax-M3.1 as the deployment configures each side (P: MoRI-IO FABRIC beside
  the Mooncake Store, D: MoRI-IO FABRIC): every ring slot region lies in the
  pool MoRI-IO registers, past a PAGE table that is the one the rings held
  apart leave.

CPU only, on the aiter stand-ins, like `test_moriio_fabric.py`.
"""

from __future__ import annotations

import types
from functools import partial
from pathlib import Path
from unittest import mock

import pytest
import torch
from aiter_stub import atom_under_stubs
from test_moriio_fabric import BLOCK as M31_BLOCK
from test_moriio_fabric import (
    M31_DRAFT_LAYERS,
    M31_HEAD_DIM,
    M31_INDEX_DIM,
    M31_KV_HEADS,
    _DraftKVBinding,
)
from torch import nn

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.kv_block_pool import KVPoolMemory, LocalPoolMemory
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.entry_arena import plan_regions
from atom.model_ops.attentions.pool_layout.sub_pool_spec import page_pool, plan_pools
from atom.spec_decode.draft_kv import DraftKvBuilder
from atom.spec_decode.draft_window import DraftWindow
from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stack():
    with atom_under_stubs() as load:
        aiter = load("aiter")
        # The stand-in's table is empty; the M3 builder looks the KV dtype up.
        aiter.dtypes.d_dtypes.update(
            fp8=torch.float8_e4m3fn, bf16=torch.bfloat16, fp32=torch.float32
        )
        yield types.SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            attn=load("atom.model_ops.attentions.aiter_attention"),
            conn=load("atom.kv_transfer.disaggregation.moriio.moriio_connector"),
            fabric=load("atom.kv_transfer.disaggregation.moriio.fabric"),
        )


def _fabric(role: str) -> dict:
    """A side's --kv-transfer-config in the deployment (the kit's fab_env.sh)."""
    return {
        "kv_role": role,
        "kv_connector": "moriio",
        "moriio_backend": "fabric",
        "moriio_mode": "write",
        "handshake_port": 6301,
    }


# P: ATOM_KV_OFFLOAD=mooncake_store folds the Store in beside MoRI-IO
# (`compose_kv_offload_config`). D runs no offload.
P_KV = {
    "kv_connector": "multi",
    "connectors": [
        _fabric("kv_producer"),
        {"kv_connector": "mooncake_store", "kv_role": "offload"},
    ],
}
D_KV = _fabric("kv_consumer")


@pytest.fixture
def fabric_pool(stack, monkeypatch):
    """`allocate_fabric_pool` on a CPU tensor, recording the range as it does;
    yields the sizes it was asked for."""
    monkeypatch.delenv("ATOM_MORIIO_MODE", raising=False)
    asked = []

    def allocate(nbytes, device):
        pool = torch.zeros(nbytes, dtype=torch.uint8)
        stack.fabric._pool_range = (pool.data_ptr(), nbytes)
        asked.append(nbytes)
        return pool

    with (
        mock.patch.object(stack.conn, "allocate_fabric_pool", allocate),
        mock.patch.object(stack.fabric, "_pool_range", None),
    ):
        yield asked


class _OneAllocation(KVPoolMemory):
    """A provider that adopts the pool whole, as UMBP's does: one zero-filled
    allocation, and a second one refused."""

    def __init__(self):
        self.made = []

    def allocate(self, nbytes, device):
        if self.made:
            raise RuntimeError("the runner asked for a second paged pool")
        self.made.append(torch.zeros(nbytes, dtype=torch.uint8, device=device))
        return self.made[-1]


def _ring_tensors(draft) -> list[torch.Tensor]:
    return [tensor for _, tensor in draft.kv_pool.region_tensors()]


def _assert_rings_in_tail(draft, pool: torch.Tensor, page_end: int) -> None:
    """Every ring region lies in `pool` past `page_end`, zeroed, and so does
    every slot region a transfer moves."""
    base, end = pool.data_ptr(), pool.data_ptr() + pool.numel()
    storage = pool.untyped_storage().data_ptr()
    for tensor in _ring_tensors(draft):
        start = tensor.data_ptr()
        assert tensor.untyped_storage().data_ptr() == storage
        assert base + page_end <= start
        assert start + tensor.numel() * tensor.element_size() <= end
        assert not tensor.any()
    regions = draft.slot_regions()
    assert regions
    for region in regions:
        assert base + page_end <= region.base_addr
        assert region.base_addr + region.total_bytes <= end


# ── The runner, on a stand-in target ─────────────────────────────────────────

BLOCK = 16
# 60 rows a reader takes (a 40-row window, the draft's 16-token page, 4 ahead):
# 4 ring entries of `BLOCK` tokens.
WINDOW = DraftWindow(
    window=40, read_page=_DraftKVBinding.page_tokens, lookahead=4, block_size=BLOCK
)
SLOTS = 3
BLOCKS = 5
PAGE_BYTES = 1280  # one block of the target's pool, 256-aligned as any entry


class _Target:
    """The target's builder as the runner backs it: one PAGE class, and the
    region of the one allocation it is handed."""

    state_owner = None

    def __init__(self):
        self.region = None

    def invalidate_pool_rows(self):
        pass

    def sub_pool_specs(self):
        return [page_pool(PAGE_BYTES)]

    def paged_pool_bytes(self, blocks):
        return PAGE_BYTES * blocks

    def allocate_kv_cache_tensors(self, *, blocks, buf):
        self.region = buf
        return {}

    def row_counts(self):
        return {}

    def allocate_per_req_cache(self, entries):
        return {}


def _draft_pool(*, layers, target_block_size):
    return MhaKvPool(
        layers=layers,
        block_size=target_block_size,
        num_kv_heads=1,
        head_dim=16,
        kv_dtype=torch.bfloat16,
    )


def _runner(stack, *, kv=None, memory=None, draft=True):
    """A runner past sizing (`SLOTS` slots, `BLOCKS` blocks): the stand-in
    target and the draft keeping its window as state, its pool `None` on a
    stage without the draft's layers (`stage_draft_state_builder`)."""
    runner = object.__new__(stack.runner.ModelRunner)
    runner.config = types.SimpleNamespace(
        kv_transfer_config=kv or {}, decode_context_parallel_size=1
    )
    runner.device = torch.device("cpu")
    runner.block_size = BLOCK
    if memory is not None:
        runner._kv_pool_memory_provider = memory
    if draft:
        runner.drafter = types.SimpleNamespace(
            model=nn.ModuleList(_DraftKVBinding(n) for n in (8, 9))
        )
    target = runner.attn_metadata_builder = _Target()
    runner.draft_kv_builder = DraftWindowStateBuilder(
        runner, _draft_pool if draft else None, WINDOW, block_size=BLOCK
    )
    target.state_owner = runner._draft_state_owner()
    plan = plan_pools(runner._sub_pool_specs(), 1 << 30, SLOTS)
    runner.pool_plan = plan.with_paged_entries(BLOCKS)
    runner.state_runtime = types.SimpleNamespace(checkpoint_spec=None)
    return runner


def _back(runner, blocks=BLOCKS) -> torch.Tensor:
    """As `allocate_kv_cache` backs the pools: the paged ones, then the
    per-request state."""
    pool = runner._back_paged_pools(blocks)
    runner._allocate_per_req_state()
    return pool


def test_the_runner_still_backs_the_pools_this_way():
    # `_back` and `_m31_rank` repeat these lines of ModelRunner.allocate_kv_cache:
    # the region the first sets aside, the second hands over.
    source = (ROOT / "atom/model_engine/model_runner.py").read_text()
    body = source[source.index("    def allocate_kv_cache(self") :]
    body = body[: body.index("\n    def ", 10)]
    steps = [
        "pool = self._back_paged_pools(num_kvcache_blocks)",
        "self._allocate_per_req_state()",
        "transfer_tensors = self.attn_metadata_builder.get_kv_transfer_tensors()",
        "self.draft_kv_builder.get_kv_transfer_tensors()",
        "transfer_tensors.set_block_count(num_kvcache_blocks)",
    ]
    positions = [body.index(step) for step in steps]
    assert positions == sorted(positions)


def test_the_rings_are_sized_as_they_are_laid_out():
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(decode_context_parallel_size=1),
        device=torch.device("cpu"),
        block_size=BLOCK,
        drafter=types.SimpleNamespace(
            model=nn.ModuleList(_DraftKVBinding(n) for n in (8, 9))
        ),
    )
    draft = DraftWindowStateBuilder(runner, _draft_pool, WINDOW, block_size=BLOCK)
    entries = {STATE_SLOT_CLASS: SLOTS}
    nbytes = draft.per_req_pool_bytes(entries)
    assert nbytes == draft.kv_pool.entry_bytes * WINDOW.first_entry(SLOTS)
    buf = torch.zeros(nbytes, dtype=torch.uint8)
    draft.allocate_per_req_cache(entries, buf=buf)
    # Entry 0, the null page, at the region's start; every byte inside it.
    assert draft.kv_pool.region_layout()[0][0] == buf.data_ptr()
    _assert_rings_in_tail(draft, buf, 0)
    assert (
        DraftWindowStateBuilder(runner, None, WINDOW).per_req_pool_bytes(entries) == 0
    )


@pytest.mark.parametrize("kv", [P_KV, D_KV], ids=["P", "D"])
def test_a_pool_its_peer_maps_holds_the_rings_past_every_page_region(
    stack, fabric_pool, kv
):
    runner = _runner(stack, kv=kv)
    pool = _back(runner)
    draft, target = runner.draft_kv_builder, runner.attn_metadata_builder
    page = PAGE_BYTES * BLOCKS
    rings = draft.per_req_pool_bytes(runner.pool_plan.entries)
    # One allocation, asked for once for both, the whole of it registered.
    assert fabric_pool == [page + rings] and pool.numel() == page + rings
    assert stack.fabric._pool_range == (pool.data_ptr(), pool.numel())
    # The PAGE region where the rings held apart leave it.
    assert target.region.data_ptr() == pool.data_ptr()
    assert target.region.numel() == page
    _assert_rings_in_tail(draft, pool, page)
    assert draft.kv_pool.entries == WINDOW.first_entry(SLOTS)
    # All of it outside the torch allocator (`allocate_kv_cache`'s cross-check).
    assert runner._kv_pool_outside_torch_bytes == pool.numel()
    # Handed over, not kept: the runner holds no view of a pool it releases.
    assert runner._per_req_backing is None


def test_a_provider_that_is_one_allocation_holds_the_rings_too(stack):
    memory = _OneAllocation()
    runner = _runner(stack, memory=memory)
    pool = _back(runner)
    draft = runner.draft_kv_builder
    page = PAGE_BYTES * BLOCKS
    rings = draft.per_req_pool_bytes(runner.pool_plan.entries)
    assert [made.numel() for made in memory.made] == [page + rings]
    assert pool is memory.made[0]
    assert runner.attn_metadata_builder.region.numel() == page
    _assert_rings_in_tail(draft, pool, page)
    assert runner._kv_pool_outside_torch_bytes == 0
    assert runner._per_req_backing is None


def test_sizing_charged_the_rings_once(stack, fabric_pool):
    runner = _runner(stack, kv=D_KV)
    pool = _back(runner)
    # The plan's STATE reservation is the rings; the null entry ahead of them
    # it never charged, held apart or not.
    assert pool.numel() == (
        runner.pool_plan.total_reserved_bytes
        + runner.draft_kv_builder.kv_pool.entry_bytes
    )


def test_a_rebuilt_pool_takes_the_rings_with_it(stack, fabric_pool):
    """A rollout wake backs everything again: the rings land in the new
    allocation, and nothing the runner kept points into the old one."""
    runner = _runner(stack, kv=D_KV)
    first = _back(runner)
    runner.draft_kv_builder.release_kv_pools()
    second = _back(runner)
    assert len(fabric_pool) == 2 and second.data_ptr() != first.data_ptr()
    _assert_rings_in_tail(runner.draft_kv_builder, second, PAGE_BYTES * BLOCKS)
    assert runner._per_req_backing is None


@pytest.mark.parametrize(
    "kv",
    [{}, {"kv_connector": "mooncake", "kv_role": "kv_producer"}],
    ids=["no-transfer", "mooncake"],
)
def test_memory_this_process_owns_keeps_the_rings_apart(stack, kv):
    runner = _runner(stack, kv=kv, memory=LocalPoolMemory())
    pool = _back(runner)
    draft = runner.draft_kv_builder
    assert pool.numel() == PAGE_BYTES * BLOCKS
    storage = pool.untyped_storage().data_ptr()
    assert all(t.untyped_storage().data_ptr() != storage for t in _ring_tensors(draft))
    assert draft.kv_pool.entries == WINDOW.first_entry(SLOTS)
    assert not any(t.any() for t in _ring_tensors(draft))
    assert runner._kv_pool_outside_torch_bytes == 0
    assert runner._per_req_backing is None


@pytest.mark.parametrize("where", ["fabric", "one-allocation"])
def test_a_stage_without_the_draft_gets_nothing(stack, fabric_pool, where):
    memory = _OneAllocation() if where == "one-allocation" else None
    runner = _runner(
        stack, kv=P_KV if memory is None else None, memory=memory, draft=False
    )
    pool = _back(runner)
    draft = runner.draft_kv_builder
    assert draft.per_req_pool_bytes(runner.pool_plan.entries) == 0
    assert pool.numel() == PAGE_BYTES * BLOCKS
    assert fabric_pool == ([] if memory is not None else [pool.numel()])
    assert runner._per_req_backing is None
    assert draft.num_state_slots == SLOTS and draft.slot_regions() == []


# ── MiniMax-M3.1, as the deployment runs it ──────────────────────────────────

# The M3.1 DSpark draft's window: 4096 rows, its 16-token ASM page, 14 ahead
# (2 * K, K = 7): 33 ring entries of 128 tokens.
M31_WINDOW = DraftWindow(window=4096, read_page=16, lookahead=14, block_size=M31_BLOCK)
M31_SLOTS = 2
M31_BLOCKS = 4
M31_STAGE_LAYERS = 3  # a few of a stage's sparse layers


class _SparseLayer(nn.Module):
    """An M3.1 sparse attention layer at TP1 -- P's stages and D's DP ranks
    alike: all four KV heads, NVFP4."""

    base_attention = True
    use_mla = False

    def __init__(self, layer_num: int):
        super().__init__()
        self.layer_num = layer_num
        self.num_kv_heads = M31_KV_HEADS
        self.head_dim = M31_HEAD_DIM
        self.impl = types.SimpleNamespace(
            is_indexed_sparse_attention=True, kv_format="nvfp4", kv_layout=None
        )


def _m31_rank(stack, *, kv, memory=None, window=True, draft=True):
    """One rank: M3.1's target builder and, on a rank holding the draft, its
    DSpark draft (`window`: kept as state, else paged), backed as
    `allocate_kv_cache` backs them, with its transfer tensors put together as
    it does. `draft` False is P's first stage, whose builder holds no pool.

    Returns the runner, its transfer tensors and the pool tensor.
    """
    attn = stack.attn
    runner = object.__new__(stack.runner.ModelRunner)
    runner.config = types.SimpleNamespace(
        kv_transfer_config=kv,
        kv_cache_dtype="fp8",
        index_cache_dtype="v4g_fp4",
        hf_config=types.SimpleNamespace(
            text_config=types.SimpleNamespace(
                sparse_attention_config={"sparse_index_dim": M31_INDEX_DIM}
            )
        ),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=7),
        decode_context_parallel_size=1,
    )
    runner.device = torch.device("cpu")
    runner.block_size = M31_BLOCK
    if memory is not None:
        runner._kv_pool_memory_provider = memory
    runner.model = nn.ModuleList(_SparseLayer(i) for i in range(M31_STAGE_LAYERS))
    builder = object.__new__(attn.AiterAttentionMetadataBuilder)
    builder.model_runner = runner
    builder.block_size = M31_BLOCK
    builder.block_ratio = 1
    builder._has_sparse_attention = True
    builder._pool_rows = None
    builder.kv_pools = {}
    runner.attn_metadata_builder = builder
    make_pool = partial(
        attn.AiterBackend.make_kv_pool,
        types.SimpleNamespace(num_key_value_heads=M31_KV_HEADS, head_dim=M31_HEAD_DIM),
        world_size=1,
        kv_dtype=torch.float8_e4m3fn,
    )
    if draft:
        runner.drafter = types.SimpleNamespace(
            model=nn.ModuleList(
                _DraftKVBinding(M31_STAGE_LAYERS + i) for i in range(M31_DRAFT_LAYERS)
            )
        )
    if window:
        runner.draft_kv_builder = DraftWindowStateBuilder(
            runner, make_pool if draft else None, M31_WINDOW
        )
    else:
        runner.draft_kv_builder = DraftKvBuilder(runner, make_pool)
    builder.state_owner = runner._draft_state_owner()
    plan = plan_pools(runner._sub_pool_specs(), 1 << 40, M31_SLOTS)
    runner.pool_plan = plan.with_paged_entries(M31_BLOCKS)
    runner.state_runtime = types.SimpleNamespace(checkpoint_spec=None)
    pool = _back(runner, M31_BLOCKS)
    tt = builder.get_kv_transfer_tensors()
    tt.merge_pages_and_slot_regions(runner.draft_kv_builder.get_kv_transfer_tensors())
    tt.set_block_count(M31_BLOCKS)
    return runner, tt, pool


def _page_table(stack, tt, pool):
    return stack.fabric.page_table(
        [page.region for page in tt.pages],
        M31_BLOCKS,
        (pool.data_ptr(), pool.numel()),
    )[2]


@pytest.mark.parametrize("kv", [P_KV, D_KV], ids=["P-last-stage", "D-rank"])
def test_m31_rings_lie_in_the_pool_moriio_registers_past_its_page_table(
    stack, fabric_pool, kv
):
    runner, tt, pool = _m31_rank(stack, kv=kv)
    base, size = stack.fabric._pool_range
    assert fabric_pool == [size] and (base, size) == (pool.data_ptr(), pool.numel())
    assert runner._kv_pool_outside_torch_bytes == size
    # What MoRI-IO registers of the PAGE regions is what the rings held apart
    # leave: the same offsets, units and roles, and the pool past them is the
    # rings' alone.
    entries = _page_table(stack, tt, pool)
    _, apart_tt, apart_pool = _m31_rank(stack, kv={}, memory=LocalPoolMemory())
    assert entries == _page_table(stack, apart_tt, apart_pool)
    draft = runner.draft_kv_builder
    assert size == apart_pool.numel() + draft.per_req_pool_bytes(
        runner.pool_plan.entries
    )
    page_end = max(offset + M31_BLOCKS * unit for offset, unit, _ in entries)
    assert page_end <= apart_pool.numel()
    # Each draft layer's k, v and their scales, slot-indexed, a ring a slot.
    assert len(tt.slot_regions) == M31_DRAFT_LAYERS * 4
    assert tt.num_slots == M31_SLOTS
    assert [r.base_addr for r in tt.slot_regions] == [
        r.base_addr for r in draft.slot_regions()
    ]
    _assert_rings_in_tail(draft, pool, page_end)


def test_m31_without_the_window_asks_for_the_pages_alone(stack, fabric_pool):
    """Byte for byte what it was: the draft's paged pool beside the target's,
    nothing after them."""
    runner, tt, pool = _m31_rank(stack, kv=D_KV, window=False)
    sizes = [
        builder.paged_pool_bytes(M31_BLOCKS)
        for builder in (runner.attn_metadata_builder, runner.draft_kv_builder)
    ]
    assert fabric_pool == [plan_regions(sizes)[1]] == [pool.numel()]
    assert runner._per_req_backing is None and not tt.slot_regions


def test_m31_p_stage_without_the_draft_registers_its_pages_alone(stack, fabric_pool):
    runner, tt, pool = _m31_rank(stack, kv=P_KV, draft=False)
    target = runner.attn_metadata_builder
    assert fabric_pool == [target.paged_pool_bytes(M31_BLOCKS)] == [pool.numel()]
    assert tt.slot_regions == [] and runner._per_req_backing is None
    assert runner.draft_kv_builder.num_state_slots == M31_SLOTS
