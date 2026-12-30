# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The runner -> proposer publication of a fused-metadata DSpark draft's
allocated pages (`DSparkProposer.stage_sampling`, called by
`ModelRunner.prepare_sample`; read by `_build_paged_block_metadata`'s fused
branch): over consecutive steps, a published count that matches the step's
requests hands `build_block_metadata` the device rows; a missing, mismatched or
already consumed one hands it the block-table lengths instead. Also: the warmup
launches the staged variant serving runs, with serving's dtypes. CPU, the real
runner and proposer code."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

T, MAX_BS = 3, 8


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            proposer=load("atom.spec_decode.dspark_proposer"),
            lossless=load("atom.spec_decode.dspark_lossless"),
        )


@pytest.fixture(autouse=True)
def isolated_topology(m, monkeypatch):
    monkeypatch.setattr(m.runner, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(m.runner, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(m.runner, "get_pcp_world_size", lambda: 1)


def _buffer(dtype):
    return SimpleNamespace(np=np.zeros(MAX_BS, dtype), gpu=torch.zeros(MAX_BS))


def _setup(m):
    """A runner fake holding the real proposer (built through `__new__`) with a
    fused stand-in model that records what `build_block_metadata` receives."""
    from atom.utils import CpuGpuBuffer
    from atom.utils.h2d import PublicationGroup

    alloc = m.lossless._sampling_buffer(MAX_BS, "cpu")
    block_tables = CpuGpuBuffer(
        MAX_BS, 4, dtype=torch.int32, device="cpu", pin_memory=False
    )
    fv = {
        "temperatures": _buffer(np.float32),
        "top_ks": _buffer(np.int32),
        "top_ps": _buffer(np.float32),
        "draft_alloc_pages": alloc,
        "block_tables": block_tables,
    }
    names = [
        "temperatures",
        "top_ks",
        "top_ps",
        "required_channel_states",
        "logprob_request_indices",
        "draft_alloc_pages",
    ]
    group = PublicationGroup(
        None, "sampling", [SimpleNamespace(name=n, buffer=n) for n in names]
    )
    received = []
    p = m.proposer.DSparkProposer.__new__(m.proposer.DSparkProposer)
    p._fused_meta = True
    p._alloc_published = 0
    p.metadata_buffers = {"draft_alloc_pages": alloc}
    p.lossless = None
    p.dcp_world_size = 1
    p._bound_draft_k_cache = lambda fc: object()  # the pool is bound
    p.mtp_k = T  # `draft_tokens_per_seq`: no rolling window, so the whole width
    p._blk_slots = torch.zeros(MAX_BS * T, dtype=torch.int64)
    p._blk_ctx_lens = torch.zeros(MAX_BS, dtype=torch.int32)
    p._blk_positions = torch.zeros(MAX_BS, T, dtype=torch.int64)
    p._blk_cu_seqlens_q = torch.zeros(MAX_BS + 1, dtype=torch.int32)

    def build_block_metadata(
        md, tables, anchors, pos, slots, ctx, pages, sched, *a, **kw
    ):
        received.append((pages, sched, kw.get("stage")))

    p.model = SimpleNamespace(
        kv_pool_spec=None, build_block_metadata=build_block_metadata
    )
    runner = SimpleNamespace(
        forward_vars=fv, drafter=p, block_size=128, verify_head=None
    )
    p.runner = runner
    return runner, p, group, received


def _step(m, runner, group, tables):
    """`prepare_sample` for a batch whose requests hold ``tables`` (one per
    request that has a block table)."""
    bs = len(tables) if isinstance(tables, list) else tables[1]
    tables = tables if isinstance(tables, list) else tables[0]
    batch = SimpleNamespace(
        total_seqs_num=bs,
        temperatures=np.zeros(bs, np.float32),
        top_ks=np.full(bs, -1, np.int32),
        top_ps=np.ones(bs, np.float32),
        required_channel=None,
        block_tables=tables,
    )
    m.runner.ModelRunner.prepare_sample(runner, batch, group)
    return group.counts[group.indices["draft_alloc_pages"]]


STAGE = (
    torch.zeros(MAX_BS, dtype=torch.int32),  # next token ids
    torch.zeros(1, dtype=torch.int64),  # the step's positions
    torch.zeros(MAX_BS, dtype=torch.int32),  # each anchor's row in them
    torch.zeros(MAX_BS, dtype=torch.int32),  # the anchor ids out
)


def _propose(p, scheduled_bs, running_bs):
    """The fused route, which always stages its anchors (`propose`)."""
    p._build_paged_block_metadata(
        SimpleNamespace(),
        SimpleNamespace(),
        torch.zeros(running_bs, dtype=torch.int64),
        scheduled_bs=scheduled_bs,
        max_seqlen_k=1 + T,
        stage=STAGE,
    )


def test_published_pages_reach_the_fused_kernel_only_for_the_step_they_match(m):
    from atom.utils.block_tables import block_table_state

    runner, p, group, received = _setup(m)
    fv = runner.forward_vars
    lengths = block_table_state(fv["block_tables"]).lengths

    # 1. three requests, each with a table, in the batch's (reordered) order;
    #    the block runs padded to 4 rows: the device rows, sliced at running_bs
    assert _step(m, runner, group, [[1] * 7, [2] * 5, [3] * 2]) == 3
    _propose(p, scheduled_bs=3, running_bs=4)
    pages, sched, stage = received[-1]
    assert isinstance(pages, torch.Tensor) and sched == 3 and stage is STAGE
    assert pages.data_ptr() == fv["draft_alloc_pages"].gpu.data_ptr()
    assert pages.shape == (4,)
    assert fv["draft_alloc_pages"].np[:3].tolist() == [7, 5, 2]

    # 2. the same count consumed: a second propose without a staged step falls
    #    back to the block-table lengths
    _propose(p, scheduled_bs=3, running_bs=4)
    assert received[-1][0] is lengths

    # 3. one request has no block table yet: the rows would not line up, so
    #    nothing is published and the lengths stand in
    assert _step(m, runner, group, ([[1] * 4, [2] * 6], 3)) is None
    _propose(p, scheduled_bs=3, running_bs=4)
    assert received[-1][0] is lengths

    # 4. published for 3, but the block drafts 2 (a count from another batch
    #    shape): not used
    assert _step(m, runner, group, [[1] * 3, [2] * 3, [3] * 3]) == 3
    _propose(p, scheduled_bs=2, running_bs=2)
    assert received[-1][0] is lengths

    # 5. and a matching one after it is used again, unpadded
    assert _step(m, runner, group, [[1] * 9, [2]]) == 2
    _propose(p, scheduled_bs=2, running_bs=2)
    pages = received[-1][0]
    assert isinstance(pages, torch.Tensor) and pages.shape == (2,)
    assert fv["draft_alloc_pages"].np[:2].tolist() == [9, 1]


def test_pages_are_staged_into_the_ring_slot_the_step_uploads(m):
    """Under PP the runner rings `forward_vars` (`_init_forward_vars_ring`
    clones every buffer per slot): a step on a later slot must stage its pages
    into THAT slot's buffer, the one its `sampling` group uploads and the fused
    branch reads, not into the proposer's slot-0 `metadata_buffers` copy."""
    runner, p, group, received = _setup(m)
    slot1 = m.lossless._sampling_buffer(MAX_BS, "cpu")
    runner.forward_vars["draft_alloc_pages"] = slot1
    assert _step(m, runner, group, [[1] * 6, [2] * 3]) == 2
    _propose(p, scheduled_bs=2, running_bs=2)
    pages = received[-1][0]
    assert isinstance(pages, torch.Tensor)
    assert pages.data_ptr() == slot1.gpu.data_ptr()
    assert slot1.np[:2].tolist() == [6, 3]
    assert p.metadata_buffers["draft_alloc_pages"].np[:2].tolist() == [0, 0]


def test_a_draft_window_ring_table_reaches_the_fused_kernel(m):
    """A draft window kept as per-request state (`draft_window_state.py`): the
    fused route reads the ring's device table, not the target's block table."""
    runner, p, _, _ = _setup(m)
    ring = torch.full((MAX_BS, 4), 7, dtype=torch.int32)
    runner.forward_vars["draft_block_tables"] = ring
    # What `_bind_kv_writers` binds for a `DraftWindowStateBuilder`.
    p._block_tables = p._window_state_block_tables
    seen = []
    p.model.build_block_metadata = lambda md, tables, *a, **kw: seen.append(tables)
    md = SimpleNamespace()
    p._build_paged_block_metadata(
        SimpleNamespace(),
        md,
        torch.zeros(3, dtype=torch.int64),
        scheduled_bs=3,
        max_seqlen_k=1 + T,
        stage=STAGE,
    )
    assert seen[0].data_ptr() == ring.data_ptr() and seen[0].shape == (3, 4)
    assert md.block_tables.data_ptr() == ring.data_ptr()


def test_a_window_rings_draft_is_addressed_by_the_rings_page(m):
    """The DSpark window ring (`DraftRingKvBuilder`) has no paged pool: asking
    its builder for one raises. An entry is one page of the ring, and a pad
    row's context the block's, at most that page."""
    from atom.spec_decode.draft_kv import DraftRingKvBuilder

    runner, p, _, _ = _setup(m)
    builder = DraftRingKvBuilder.__new__(DraftRingKvBuilder)
    p.model.kv_pool_spec = object()
    runner.draft_kv_builder = p._ring_kv = builder
    seen = []
    p.model.build_block_metadata = lambda *a, **kw: seen.append(a[-2:])
    for page in (64, 2):
        builder.ring = SimpleNamespace(page_tokens=page)
        _propose(p, scheduled_bs=1, running_bs=1)
    assert seen == [(64, 1 + T), (2, 2)]
    p._ring_kv = None
    with pytest.raises(RuntimeError, match="no paged pool"):
        _propose(p, scheduled_bs=1, running_bs=1)


def test_an_unfused_drafter_stages_nothing(m):
    runner, p, group, _ = _setup(m)
    p._fused_meta = False
    assert _step(m, runner, group, [[1] * 7]) is None
    assert p._alloc_published == 0


def test_warmup_launches_the_staged_variant_with_serving_dtypes(m, monkeypatch):
    """Serving stages the anchors in the metadata kernel; the warmup must
    compile that variant (int32 ids and rows, int64 positions), not the
    unstaged one, or the first served step pays a JIT."""
    _, p, _, received = _setup(m)
    fc = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=False), attn_metadata=SimpleNamespace()
    )
    monkeypatch.setattr(m.proposer, "get_forward_context", lambda: fc)
    p.speculative_config = SimpleNamespace(use_dspark_with_draft=lambda: True)
    p.device = torch.device("cpu")
    p.model.supports_block_graph = True
    anchor_ids = torch.full((4,), -1, dtype=torch.int32)
    anchor_positions = torch.full((4,), -1, dtype=torch.int64)
    p._block_warmup_inputs(4, anchor_ids=anchor_ids, anchor_positions=anchor_positions)
    _, sched, stage = received[-1]
    assert sched == 4 and stage is not None
    next_ids, positions, rows, ids_out = stage
    assert next_ids.dtype == rows.dtype == torch.int32
    assert positions.dtype == torch.int64
    assert ids_out is anchor_ids
    assert int(next_ids.abs().sum()) == int(rows.abs().sum()) == 0
