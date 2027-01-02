# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A sliding-window draft's ring (`draft_window.py`) and its builder."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.per_request_state import STATE_MODEL_TYPES, state_rebuild
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.paged_state_copy import plan_segmented_copy
from atom.model_ops.attentions.pool_layout.sub_pool_spec import Pool
from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout
from atom.model_ops.attentions.token_layout.decode import decode_positions
from atom.model_ops.attentions.token_layout.prefill import prefill_positions
from atom.spec_decode import draft_window as dw
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS, gather_context_rows
from atom.spec_decode.draft_window import DraftWindow
from atom.spec_decode.draft_window_state import (
    DRAFT_STATE_GROUP,
    DraftWindowStateBuilder,
)
from atom.utils import CpuGpuBuffer

BLOCK = 16
WINDOW = DraftWindow(
    window=40, read_page=4, lookahead=4, block_size=BLOCK
)  # 48 tokens a reader takes: 3 ring entries


def _pool(layers=2, heads=1, head_dim=16):
    return MhaKvPool(
        layers=layers,
        block_size=BLOCK,
        num_kv_heads=heads,
        head_dim=head_dim,
        kv_dtype=torch.bfloat16,
    )


class _Group:
    """An H2D group: `publish` copies each counted member's rows up."""

    def __init__(self):
        self.counts, self.published, self._members = {}, 0, {}

    def set_count(self, buffer, count):
        self.counts[id(buffer)] = count
        self._members[id(buffer)] = buffer

    def publish(self):
        for key, count in self.counts.items():
            buffer = self._members[key]
            buffer.gpu[:count].copy_(buffer.cpu[:count])
        self.published += 1


def _host_table(slots, cols, window=WINDOW):
    """The ring table by formula: entry 1 + s * ring + j % ring, 0 for slot -1."""
    slots = np.asarray(slots, dtype=np.int64)
    ring = window.ring_blocks
    table = 1 + slots[:, None] * ring + np.arange(cols) % ring
    table[slots < 0] = 0
    return table


def _runner(max_bs=4, cols=12, tokens=64):
    def buffer(*shape, dtype):
        return CpuGpuBuffer(*shape, dtype=dtype, device="cpu", pin_memory=False)

    forward_vars = {
        "block_tables": buffer(max_bs, cols, dtype=torch.int32),
        "slot_mapping": buffer(tokens, dtype=torch.int64),
        "positions": buffer(tokens, dtype=torch.int64),
        "batch_id_per_q_token": buffer(tokens, dtype=torch.int32),
        "cu_seqlens_q": buffer(max_bs + 1, dtype=torch.int32),
    }
    return SimpleNamespace(
        config=SimpleNamespace(decode_context_parallel_size=1, max_num_seqs=max_bs),
        device=torch.device("cpu"),
        block_size=BLOCK,
        forward_vars=forward_vars,
        h2d_groups={DRAFT_STATE_GROUP: _Group()},
    )


def _query(var, lengths, running_bs, running_tokens, is_padding=False):
    """A step's query layout, as `prepare_query_metadata` stages it."""
    build_query_layout(
        np.asarray(lengths, dtype=np.int32),
        running_bs,
        running_tokens,
        cu_seqlens_q=var["cu_seqlens_q"].np,
        batch_ids=var["batch_id_per_q_token"].np,
        is_padding=is_padding,
    )


def _builder(runner=None, *, pool=True, window=WINDOW):
    runner = runner or _runner()
    builder = DraftWindowStateBuilder(
        runner, (lambda **_: None) if pool else None, window
    )
    if pool:
        builder._kv_pool = _pool()
        # Two draft layers reading the page the ring is sized for.
        builder._pool_rows = {
            DRAFT_KV_ROWS: {_Binding(n, window.read_page): n for n in range(2)}
        }
    return builder


def test_the_ring_is_a_state_class_and_no_page_share():
    builder = _builder()
    [spec] = builder.sub_pool_specs()
    assert spec.pool is Pool.STATE and spec.name == STATE_SLOT_CLASS
    assert spec.entry_bytes == builder.kv_pool.entry_bytes * WINDOW.ring_blocks
    assert builder.paged_pool_bytes(100) == 0


def test_a_stage_without_the_draft_declares_the_same_state_at_no_bytes():
    builder = _builder(pool=False)
    [spec] = builder.sub_pool_specs()
    assert spec.pool is Pool.STATE and spec.entry_bytes == 0
    assert builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3}) == {}
    assert builder.num_state_slots == 3
    assert builder.slot_regions() == [] and builder.state_entry_views(1) == []
    assert builder.checkpoint_image_bytes() is None
    assert builder.state_transfer() == _builder().state_transfer()
    op = SimpleNamespace(layout_id="x", total_bytes=0, unit_ids=[0], src_slot=0)
    builder.execute_paged_state_copies([op], [op])  # no ring, no byte to copy
    runner = builder.model_runner
    builder.stage_step(SimpleNamespace(), running_bs=2, running_tokens=4)
    assert runner.h2d_groups[DRAFT_STATE_GROUP].published == 0  # nothing reads it


def test_a_ring_is_refused_for_a_draft_reading_another_page():
    builder = _builder()
    builder._pool_rows = {DRAFT_KV_ROWS: {_Binding(0, 2 * WINDOW.read_page): 0}}
    with pytest.raises(ValueError, match="sized for 4"):
        builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})


def test_the_transfer_is_a_plain_copy_of_the_ring():
    transfer = _builder().state_transfer()
    assert transfer.copies and not transfer.readable_midstep
    assert transfer.paged_layout_id == "dspark-window-v1:w40r3"


def test_rings_are_allocated_past_a_null_entry():
    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    assert builder.kv_pool.entries == 1 + 3 * WINDOW.ring_blocks


def test_slot_regions_address_each_slot_ring():
    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    regions = builder.slot_regions()
    layout = builder.kv_pool.region_layout()
    assert len(regions) == len(layout)
    for region, (base, entry_bytes) in zip(regions, layout):
        assert region.unit_bytes == WINDOW.ring_blocks * entry_bytes
        assert region.unit_addr(2) == base + (1 + 2 * WINDOW.ring_blocks) * entry_bytes
    assert sum(r.unit_bytes for r in regions) == builder.checkpoint_image_bytes()


def test_relocating_a_slot_moves_its_ring_and_only_its_ring():
    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    for _, tensor in builder.kv_pool.region_tensors():
        tensor.view(torch.uint8).fill_(0)
    views = builder.state_entry_views(0)
    for view in views:
        view.fill_(7)
    builder.relocate_state_slots([(0, 2)])
    assert all(bool((v == 7).all()) for v in builder.state_entry_views(2))
    assert all(not v.any() for v in builder.state_entry_views(1))


def test_a_step_publishes_each_rows_ring_start_and_slot_and_builds_the_table_on_device():
    runner = _runner()
    builder = _builder(runner)
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    builder.declare_step_buffers(runner.forward_vars)
    var = runner.forward_vars
    # Two requests in slots 2 and 0: 6 rows ending at 100, 3 rows ending at 10.
    positions = [94, 95, 96, 97, 98, 99, 7, 8, 9, 0]
    rows = [0, 0, 0, 0, 0, 0, 1, 1, 1, -1]
    var["positions"].np[: len(positions)] = positions
    _query(var, [6, 3], 3, len(positions))
    assert var["batch_id_per_q_token"].np[: len(rows)].tolist() == rows
    batch = SimpleNamespace(state_rows=[0, 1], state_slots_committed=[2, 0])
    builder.stage_step(batch, running_bs=3, running_tokens=len(positions))

    table = var["draft_block_tables"].numpy()
    assert (table[:3] == _host_table([2, 0, -1], table.shape[1])).all()
    slots = var["draft_ring_slots"].np[: len(positions)]
    expected = WINDOW.context_slots(
        np.array(positions[:-1]), np.array(rows[:-1]), [100, 10], [2, 0]
    )
    assert (slots[:-1] == expected).all() and slots[-1] == -1
    # a slot's ring entry for each row, as the table addresses it
    for i, (pos, row) in enumerate(zip(positions[:-1], rows[:-1])):
        block = table[row, pos // BLOCK]
        assert slots[i] in (-1, block * BLOCK + pos % BLOCK)
    group = runner.h2d_groups[DRAFT_STATE_GROUP]
    assert group.published == 1
    # what goes up: each row's start and each target row's slot, not the table
    assert group.counts == {
        id(var["draft_ring_starts"]): 3,
        id(var["draft_ring_slots"]): len(positions),
    }


def test_the_table_is_rebuilt_on_the_device_each_step_and_rows_past_the_batch_kept():
    runner = _runner()
    builder = _builder(runner)
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    builder.declare_step_buffers(runner.forward_vars)
    var = runner.forward_vars
    _query(var, [1, 1, 1, 1], 4, 4)
    var["positions"].np[:4] = [5, 6, 7, 8]
    first = SimpleNamespace(state_rows=[0, 1, 2, 3], state_slots_committed=[0, 1, 2, 1])
    builder.stage_step(first, running_bs=4, running_tokens=4)
    cols = var["draft_block_tables"].shape[1]
    assert (var["draft_block_tables"].numpy() == _host_table([0, 1, 2, 1], cols)).all()
    # A smaller batch, reordered: rows 0-1 are rebuilt, rows 2-3 keep the last step's.
    second = SimpleNamespace(state_rows=[1], state_slots_committed=[2])
    _query(var, [1, 1], 2, 2)
    builder.stage_step(second, running_bs=2, running_tokens=2)
    assert (var["draft_block_tables"].numpy() == _host_table([-1, 2, 2, 1], cols)).all()


def test_a_row_holding_no_state_shifts_no_other_rows_ring():
    runner = _runner()
    builder = _builder(runner)
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    builder.declare_step_buffers(runner.forward_vars)
    var = runner.forward_vars
    # Rows 0 and 2 hold slots 2 and 0; row 1 holds no state.
    positions = [98, 99, 40, 41, 8, 9]
    var["positions"].np[: len(positions)] = positions
    _query(var, [2, 2, 2], 3, len(positions))
    batch = SimpleNamespace(state_rows=[0, 2], state_slots_committed=[2, 0])
    builder.stage_step(batch, running_bs=3, running_tokens=len(positions))

    table = var["draft_block_tables"].numpy()
    assert not table[1].any() and table[2, 0] == 1
    slots = var["draft_ring_slots"].np[: len(positions)]
    expected = WINDOW.context_slots(
        np.array([98, 99, 8, 9]), np.array([0, 0, 1, 1]), [100, 10], [2, 0]
    )
    assert (slots[[0, 1, 4, 5]] == expected).all() and (slots[2:4] == -1).all()


def test_dcp_is_refused():
    runner = _runner()
    runner.config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP"):
        _builder(runner)


class _Binding:
    """A draft attention module as the pool walk sees it."""

    def __init__(self, layer_num, page_tokens):
        self.layer_num, self.page_tokens = layer_num, page_tokens


def test_a_wider_decode_tp_takes_its_heads_of_every_page():
    """The cut a producer makes (`slot_region_tp_segments`, applied as in
    `_execute_block_slot_transfer`) hands decode rank r its heads of every page
    the writer views an entry in: here two 8-token pages of a 16-token block."""
    from atom.kv_transfer.disaggregation.types import KVTransferTensors
    from atom.spec_decode.draft_kv import DRAFT_KV_ROWS

    heads, page = 2, 8
    builder = _builder(
        window=DraftWindow(window=40, read_page=page, lookahead=4, block_size=BLOCK)
    )
    builder._kv_pool = MhaKvPool(
        layers=2,
        block_size=BLOCK,
        num_kv_heads=heads,
        head_dim=16,
        kv_dtype=torch.bfloat16,
    )
    builder._pool_rows = {DRAFT_KV_ROWS: {_Binding(n, page): n for n in range(2)}}
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    for layer in range(2):
        k, v = builder.kv_pool.kv_views(layer)
        n, nh, hdx, bs, x = k.shape
        k_pages = k.view(n * (bs // page), nh, hdx, page, x)
        v_pages = v.view(n * (bs // page), nh, page // x, v.shape[3], x)
        for h in range(heads):  # through the writer's page view
            k_pages[:, h] = h + 1
            v_pages[:, h] = h + 1

    tensors = builder.get_kv_transfer_tensors()
    assert tensors.num_slots == 3 and not any(tensors.slot_region_tp_replicated)
    rows = builder._slot_rows(1)
    for (_, tensor), segments in zip(
        builder.kv_pool.region_tensors(), tensors.slot_region_tp_segments
    ):
        slot = tensor[rows].reshape(-1)
        assert sum(segments) == slot.numel()
        for rank in range(heads):
            got, offset = [], 0
            for seg in segments:
                piece = seg // heads
                got.append(slot[offset + rank * piece : offset + (rank + 1) * piece])
                offset += seg
            values = torch.cat(got).view(torch.bfloat16)
            assert bool((values == rank + 1).all()), (rank, values.unique())
    target = KVTransferTensors()
    target.merge_pages_and_slot_regions(tensors)
    assert target.slot_regions == tensors.slot_regions and target.num_slots == 3
    assert target.slot_region_tp_segments == tensors.slot_region_tp_segments


def test_an_image_is_read_from_the_targets_units_in_copy_order():
    from atom.kv_transfer.disaggregation.types import KVTransferRegion

    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    image = builder.checkpoint_image_bytes()
    unit = 3 * image // 4  # so an image takes two units, the second partly
    regions = [
        KVTransferRegion(
            base_addr=1000, total_bytes=10 * unit // 2, unit_bytes=unit // 2
        ),
        KVTransferRegion(
            base_addr=90000, total_bytes=10 * unit // 2, unit_bytes=unit // 2
        ),
    ]
    builder._target_regions_cache = regions
    builder.model_runner.state_runtime = SimpleNamespace(
        checkpoint_spec=SimpleNamespace(image_bytes=image, page_unit_bytes=unit)
    )
    ptrs, sizes = builder.page_unit_segments([5, 7, 9])
    # The state tier's packer takes int64 arrays (`pack_segments`).
    assert ptrs.dtype == sizes.dtype == np.int64
    assert int(sizes.sum()) == image
    assert ptrs[:3].tolist() == [
        regions[0].unit_addr(5),
        regions[1].unit_addr(5),
        regions[0].unit_addr(7),
    ]


def _image_regions(builder):
    """Two target PAGE regions over which an image takes two units."""
    from atom.kv_transfer.disaggregation.types import KVTransferRegion

    image = builder.checkpoint_image_bytes()
    unit = 3 * image // 4
    builder.model_runner.state_runtime = SimpleNamespace(
        checkpoint_spec=SimpleNamespace(image_bytes=image, page_unit_bytes=unit)
    )
    return [
        KVTransferRegion(base_addr=b, total_bytes=10 * unit // 2, unit_bytes=unit // 2)
        for b in (1000, 90000)
    ]


def test_a_rebuilt_pool_moves_the_rings_and_images_with_it():
    """A rollout wake re-allocates the pools (`invalidate_pool_rows` first):
    the ring and target addresses a copy uses must be the new ones."""
    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    old_pool = builder.kv_pool  # held, so the new pool cannot reuse its memory
    builder._target_regions_cache = _image_regions(builder)
    builder._target_units()
    builder.slot_regions()
    builder.invalidate_pool_rows()
    assert builder._target_regions_cache is None
    assert builder._target_units_cache is None
    builder._kv_pool = _pool()
    builder._pool_rows = {
        DRAFT_KV_ROWS: {_Binding(n, WINDOW.read_page): n for n in range(2)}
    }
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    expected = [base + entry for base, entry in builder.kv_pool.region_layout()]
    assert [r.base_addr for r in builder.slot_regions()] == expected
    assert expected != [base + entry for base, entry in old_pool.region_layout()]


def test_warmup_copies_one_image_onto_itself(monkeypatch):
    import atom.spec_decode.draft_window_state as dws

    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    builder._target_regions_cache = _image_regions(builder)
    launched = []
    monkeypatch.setattr(dws, "launch_copy_descriptor", lambda d, p: launched.append(d))
    builder.warmup_per_req_cache()
    [rows] = launched
    rows = rows.cpu().numpy() if hasattr(rows, "cpu") else np.asarray(rows)
    assert len(rows) == builder._copy_plan().num_spans
    assert (rows[:, 0] == rows[:, 1]).all() and rows[:, 2].sum() > 0


M31 = dw.DraftWindow(window=4096, read_page=16, lookahead=14, block_size=128)
# The ring a P/D config that keeps the window as state gets: with the
# late-anchor blocks past what a reader takes. Elsewhere the plain `M31`.
M31_KEPT = dw.DraftWindow(
    window=4096,
    read_page=16,
    lookahead=14,
    block_size=128,
    extra_blocks=dw.LATE_ANCHOR_BLOCKS,
)


def test_the_m31_ring():
    assert M31.read_tokens == 4126
    assert M31.ring_blocks == 33


def test_a_rings_start_and_the_null_entry():
    assert M31.ring_starts(np.array([0, 2, -1])).tolist() == [1, 1 + 2 * 33, 0]


def test_a_window_holds_distinct_entries_of_its_own_ring():
    """The table a step builds: any `ring_blocks` columns of a row in a row,
    distinct entries of that row's ring alone."""
    runner = _runner(cols=200)
    builder = _builder(runner, window=M31)
    builder.declare_step_buffers(runner.forward_vars)
    var = runner.forward_vars
    _query(var, [1], 1, 1)
    var["positions"].np[0] = 0
    builder.stage_step(SimpleNamespace(state_rows=[0], state_slots_committed=[3]), 1, 1)
    table = var["draft_block_tables"].numpy()[0]
    span = M31.ring_blocks
    assert table.min() >= M31.first_entry(3) and table.max() < M31.first_entry(4)
    for first in range(200 - span):
        assert len(set(table[first : first + span])) == span


def _sequences_for(ends, lengths):
    """Rows of a step: each request's last `length` positions up to `end`."""
    positions, row_seq = [], []
    for seq, (end, length) in enumerate(zip(ends, lengths)):
        positions += list(range(end - length, end))
        row_seq += [seq] * length
    return np.array(positions), np.array(row_seq)


def test_context_slots_drop_rows_below_the_ring():
    ends = np.array([10_000, 300])
    positions, row_seq = _sequences_for(ends, [6_000, 300])
    slots = M31.context_slots(positions, row_seq, ends, np.array([0, 1]))
    first = slots[:6_000]
    kept = first >= 0
    assert kept.sum() == M31.ring_tokens
    assert positions[:6_000][kept].min() == 10_000 - M31.ring_tokens
    # Every kept row of one launch lands on its own slot.
    assert len(set(first[kept])) == kept.sum()
    assert (slots[6_000:6_300] >= 0).all()


def test_a_kept_row_lands_at_its_block_and_offset():
    slots = M31.context_slots(
        np.array([4_500]), np.array([0]), np.array([4_501]), np.array([1])
    )
    block = 1 + 33 + (4_500 // 128) % 33
    assert slots[0] == block * 128 + 4_500 % 128


def test_context_slots_are_the_ring_tables_entries():
    """Each kept row's slot is the entry the ring formula (`_host_table`) gives
    its block; a request without a slot (-1) keeps none."""
    rng = np.random.default_rng(0)
    slots = rng.permutation(64)[:24]
    slots[0] = -1
    ends = rng.integers(1, 200_000, size=24)
    positions, row_seq = _sequences_for(ends, np.minimum(ends, 300))
    got = M31.context_slots(positions, row_seq, ends, slots)
    table = _host_table(slots, -(-200_000 // 128), M31)
    blocks = table[row_seq, positions // 128]
    keep = (positions >= ends[row_seq] - M31.ring_tokens) & (slots[row_seq] >= 0)
    assert (got == np.where(keep, blocks * 128 + positions % 128, -1)).all()
    assert (got[row_seq == 0] == -1).all()


def _ring_slots_by_scatter_max(window, slots, positions, batch_ids, bs, tokens):
    """Each row's ring slot with every request's end a scatter-max of its rows'
    positions, rows of no request or no slot -1: what `stage_step` must match."""
    positions = positions[:tokens]
    row_seq = batch_ids[:tokens].astype(np.int64)
    real = (row_seq >= 0) & (row_seq < bs)
    real[real] &= slots[row_seq[real]] >= 0
    seq_ends = np.zeros(bs, dtype=np.int64)
    np.maximum.at(seq_ends, row_seq[real], positions[real] + 1)
    out = np.full(tokens, -1, dtype=np.int64)
    seq, pos = row_seq[real], positions[real]
    start = 1 + slots[seq] * window.ring_blocks
    ring = (start + (pos // window.block_size) % window.ring_blocks) * window.block_size
    keep = pos >= seq_ends[seq] - window.ring_tokens
    out[real] = np.where(keep, ring + pos % window.block_size, -1)
    return out


def _random_step(rng, var, max_bs, max_tokens):
    """A random decode or prefill step staged as its builder stages it; returns
    `(slots, running_bs, running_tokens)`."""
    running_bs = int(rng.integers(1, max_bs + 1))
    scheduled_bs = int(rng.integers(0, running_bs + 1))
    decode = bool(rng.integers(2))
    if decode:
        lengths = np.full(scheduled_bs, rng.integers(1, 9), dtype=np.int32)
    else:
        lengths = rng.integers(1, 200, size=scheduled_bs).astype(np.int32)
    total = int(lengths.sum())
    running_tokens = min(total + int(rng.integers(0, 6)), max_tokens)
    query = lengths
    is_padding = not scheduled_bs and not decode
    if is_padding:
        running_tokens = max(running_tokens, 1)
        query = np.array([running_tokens], dtype=np.int32)  # a padding request
    var["positions"].np[:] = rng.integers(0, 1 << 20, size=max_tokens)
    var["batch_id_per_q_token"].np[:] = rng.integers(-1, max_bs, size=max_tokens)
    _query(var, query, running_bs, running_tokens, is_padding)
    cu = var["cu_seqlens_q"].np
    if decode:
        context = lengths + rng.integers(0, 400, size=scheduled_bs)
        positions = decode_positions(context, lengths, cu)
    else:
        cached = rng.integers(0, 400, size=scheduled_bs)
        positions = prefill_positions(
            np.arange(total), cached, cu[: scheduled_bs + 1], lengths
        )
    var["positions"].np[:total] = positions
    var["positions"].np[total:running_tokens] = 0
    slots = np.full(running_bs, -1, dtype=np.int64)
    held = rng.random(scheduled_bs) < 0.8
    slots[:scheduled_bs][held] = rng.permutation(16)[: int(held.sum())]
    return slots, running_bs, running_tokens


def test_a_steps_ring_slots_match_a_scatter_max_of_each_requests_end():
    """`stage_step` reads a request's end off its last row (`cu_seqlens_q`):
    the same slots as a scatter-max over every row, on random steps. A step longer
    than a ring leaves the context write the rows with a slot, once."""
    max_bs, max_tokens = 8, 2048
    runner = _runner(max_bs=max_bs, tokens=max_tokens)
    builder = _builder(runner)
    builder.declare_step_buffers(runner.forward_vars)
    var = runner.forward_vars
    rng = np.random.default_rng(0)
    for _ in range(500):
        slots, bs, tokens = _random_step(rng, var, max_bs, max_tokens)
        rows = np.flatnonzero(slots >= 0)
        batch = SimpleNamespace(state_rows=rows, state_slots_committed=slots[rows])
        builder.stage_step(batch, bs, tokens)
        expected = _ring_slots_by_scatter_max(
            WINDOW,
            slots,
            var["positions"].np,
            var["batch_id_per_q_token"].np,
            bs,
            tokens,
        )
        assert (var["draft_ring_slots"].np[:tokens] == expected).all()
        assert (var["draft_ring_starts"].np[:bs, 0] == WINDOW.ring_starts(slots)).all()
        token_rows = torch.arange(int(var["cu_seqlens_q"].np[bs]))
        kept = token_rows[torch.from_numpy(expected[: len(token_rows)]) >= 0]
        cut = builder.take_kept_rows()
        if len(token_rows) <= WINDOW.ring_tokens or len(kept) == len(token_rows):
            assert cut is None
            continue
        assert cut.tolist() == kept.tolist()
        if len(kept):
            taps = [token_rows[:, None], -token_rows[:, None]]
            taps, positions = gather_context_rows(cut, taps, token_rows)
            assert torch.equal(torch.cat(taps, 1), torch.stack((kept, -kept), 1))
            step = token_rows.nbytes * taps[0].shape[1]  # whatever part is kept
            assert taps[0].untyped_storage().nbytes() == step
            assert torch.equal(positions, kept)
    with pytest.raises(RuntimeError, match="no step staged"):
        builder.take_kept_rows()


def _segments_by_address(regions, unit_ids, units, image):
    """An image's `(addresses, sizes)` a unit and a region at a time."""
    ptrs, sizes, left = [], [], image
    for unit in list(unit_ids)[:units]:
        for region in regions:
            if left <= 0:
                break
            ptrs.append(region.unit_addr(unit))
            sizes.append(min(region.unit_bytes, left))
            left -= sizes[-1]
    return ptrs, sizes


@pytest.mark.parametrize(
    "layers,heads,head_dim", [(2, 4, 16), (2, 2, 16), (2, 1, 16), (3, 1, 8)]
)
def test_checkpoint_addresses_are_each_units_regions_by_address(
    monkeypatch, layers, heads, head_dim
):
    """On a real target pool: the plan's sizes, a state tier's segments and a
    step's copy descriptor are what `unit_addr` gives a unit and region at a time."""
    import atom.spec_decode.draft_window_state as dws

    builder = _builder()
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    target = _pool(layers, heads, head_dim)
    target.allocate(40, torch.device("cpu"))
    pages = target.transfer_pages("mha", "mha", list(range(layers)))
    regions = [page.region for page in pages]
    runner = builder.model_runner
    runner.attn_metadata_builder = SimpleNamespace(
        get_kv_transfer_tensors=lambda: SimpleNamespace(pages=pages)
    )
    image = builder.checkpoint_image_bytes()
    unit = sum(r.unit_bytes for r in regions)
    units = -(-image // unit)
    runner.state_runtime = SimpleNamespace(
        checkpoint_spec=SimpleNamespace(
            image_bytes=image,
            page_unit_bytes=unit,
            layout_id="w",
            op_bytes=(units + 1) * unit,
        )
    )
    plan = builder._copy_plan()
    expected = plan_segmented_copy(
        [r.unit_bytes for r in builder.slot_regions()],
        [r.unit_bytes for r in regions] * units,
        image,
    )
    for field in ("src_seg", "src_off", "dst_seg", "dst_off", "length"):
        assert (getattr(plan, field) == getattr(expected, field)).all(), field

    rng = np.random.default_rng(units)
    # One id past the image's units, as a PP op naming the stages' joint count.
    ids = [rng.permutation(40)[: units + 1].tolist() for _ in range(5)]
    for unit_ids in ids:
        ptrs, sizes = builder.page_unit_segments(unit_ids)
        want_ptrs, want_sizes = _segments_by_address(regions, unit_ids, units, image)
        assert ptrs.tolist() == want_ptrs and sizes.tolist() == want_sizes
    with pytest.raises(IndexError):
        builder.page_unit_segments([40])

    def op(unit_ids, src=-7, dst=-7):
        return SimpleNamespace(
            layout_id="w",
            total_bytes=(units + 1) * unit,
            unit_ids=unit_ids,
            src_slot=src,
            dst_slot=dst,
        )

    stores = [op(ids[0], src=2), op(ids[1], src=0), op(ids[2], src=1)]
    restores = [op(ids[3], dst=1), op(ids[4], dst=2)]
    launched = []
    monkeypatch.setattr(dws, "launch_copy_descriptor", lambda d, p: launched.append(d))
    builder.execute_paged_state_copies(stores, restores)
    [descriptor] = launched
    want = np.zeros((5 * plan.num_spans, 3), dtype=np.int64)
    at = 0
    for ops, storing in ((stores, True), (restores, False)):
        slots = [o.src_slot if storing else o.dst_slot for o in ops]
        slot_bases = np.array(
            [[r.unit_addr(s) for r in builder.slot_regions()] for s in slots]
        )
        unit_bases = np.array(
            [[r.unit_addr(u) for u in o.unit_ids[:units] for r in regions] for o in ops]
        )
        end = at + len(ops) * plan.num_spans
        plan.write_descriptor(want[at:end], slot_bases, unit_bases, forward=storing)
        at = end
    assert (descriptor.numpy() == want).all()


# Both sides of a P/D pair: each carries the late-anchor blocks.
PD = (
    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
    {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
    # A Mooncake decode on kv_both is a consumer by Mooncake's own rule.
    {"kv_connector": "mooncake", "kv_role": "kv_both"},
    # Spellings the factory accepts: classified by canonical name.
    {"kv_connector": "Mooncake", "kv_role": "kv_consumer"},
    {"kv_connector": " MOONCAKE ", "kv_role": "kv_producer"},
    {  # a P/D producer beside an offload tier
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "Mooncake", "kv_role": "kv_producer"},
            {"kv_connector": "mooncake_store", "kv_role": "kv_both"},
        ],
    },
)


def _config(
    arch="DSparkMiniMaxDraftModel",
    window=4096,
    *,
    on=True,
    model_type="minimax_m3",
    transfer=None,
):
    """An M3.1 TP1 config with a DSpark draft; ``on``: `draft_window_state`."""
    draft = SimpleNamespace(
        architectures=[arch], sliding_window=window, num_key_value_heads=4
    )
    spec = SimpleNamespace(draft_model_hf_config=draft, num_speculative_tokens=7)
    return SimpleNamespace(
        speculative_config=spec,
        kv_cache_block_size=128,
        tensor_parallel_size=1,
        enable_dp_attention=False,
        dspark=SimpleNamespace(draft_window_state=on),
        enable_rapidserve=False,
        kv_transfer_config=transfer or {},
        decode_context_parallel_size=1,
        hf_config=SimpleNamespace(
            architectures=["MiniMaxM3ForCausalLM"], model_type=model_type
        ),
    )


def test_the_m31_draft_keeps_its_window_as_state_when_asked():
    assert dw.draft_window(_config()) == M31
    assert dw.draft_window_refusal(_config()) is None


@pytest.mark.parametrize("transfer", PD)
def test_both_sides_of_a_pd_pair_carry_the_late_anchor_blocks(transfer):
    assert dw.draft_window(_config(transfer=transfer)) == M31_KEPT


@pytest.mark.parametrize(
    "transfer",
    [
        None,  # standalone
        {"kv_connector": "mooncake_store", "kv_role": "kv_both"},  # offload only
    ],
)
def test_a_server_with_no_pd_peer_keeps_the_plain_ring(transfer):
    assert dw.draft_window(_config(transfer=transfer)) == M31


@pytest.mark.parametrize("transfer, ring", [(None, M31), (PD[0], M31_KEPT)])
def test_a_prefill_rebuilds_the_state_by_writing_the_ring(transfer, ring):
    assert state_rebuild(_config(transfer=transfer)).tokens == ring.ring_tokens
    assert state_rebuild(_config(on=False, transfer=transfer)) is None


@pytest.mark.parametrize(
    "transfer, late",
    [
        ({"kv_connector": "mooncake", "kv_role": "kv_producer"}, 370),
        ({"kv_connector": "mooncake"}, 370),  # default role: a producer
        (PD[4], 370),  # a differently spelled producer
        (PD[5], 370),  # a producer beside an offload tier
        ({"kv_connector": "mooncake", "kv_role": "kv_consumer"}, 0),
        ({"kv_connector": "mooncake", "kv_role": "kv_both"}, 0),  # a decode
        (None, 0),  # standalone
        ({"kv_connector": "mooncake_store", "kv_role": "kv_producer"}, 0),
    ],
)
def test_only_a_pd_producer_gets_the_late_window(transfer, late):
    """`state_rebuild` sets the late window (`late_anchor_tokens`) only where
    late anchors are filed: a P/D producer. Its decode carries the same ring
    (`extra_blocks`) and files none; an offload tier's kv_producer is no P/D
    role."""
    assert state_rebuild(_config(transfer=transfer)).late_anchor_tokens == late


def test_a_resume_reads_back_the_window_of_a_rebuilt_state():
    """A checkpoint is on a block boundary, on the window's read page grid."""
    assert M31.block_size % M31.read_page == 0 and M31.window % M31.read_page == 0
    assert state_rebuild(_config()).resume_read_tokens == M31.window < M31.ring_tokens


@pytest.mark.parametrize("boundary_blocks", [1, 7, 40])
def test_the_draft_reads_from_a_rebuilt_checkpoint_only_rows_the_rebuild_wrote(
    boundary_blocks,
):
    """The draft's own window read (`_window_rows`), from a resume on a block
    boundary of a state rebuilt at b: from b + `resume_read_tokens` on (the checkpoint
    floor) it reads no row before b; one block lower it would."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        dspark = load("atom.models.minimax_m3.dspark")
    block, read = M31.block_size, state_rebuild(_config()).resume_read_tokens
    b = boundary_blocks * block
    rows = M31.lookahead + 2  # a resumed forward's first rows, from its resume point

    def first_row_read(pos: int) -> int:
        pages = (pos + rows) // 16 + 2
        tables = torch.empty(rows, pages, dtype=torch.int32)
        dspark._window_rows(
            torch.arange(2 * pages, dtype=torch.int32),
            torch.tensor([pos + rows], dtype=torch.int32),
            torch.arange(pos, pos + rows),
            torch.zeros(rows, dtype=torch.int64),
            M31.window,
            rows,
            torch.empty(rows, dtype=torch.int64),
            tables,
            torch.empty(rows, dtype=torch.int32),
        )
        return int(tables[:, 0].min()) * 16

    for pos in range(b + read, b + read + M31.ring_tokens, block):
        assert first_row_read(pos) >= b, pos
    assert first_row_read(b + read - block) < b


@pytest.mark.parametrize("on", [True, False])
def test_a_real_config_carries_the_rings_rebuild_to_the_block_manager(monkeypatch, on):
    """`Config.state_rebuild`, what `BlockManager` reads, from a real `Config`
    with M3.1's DSpark draft: its ring and window under `draft_window_state`,
    None without it."""
    from transformers import PretrainedConfig

    from atom.config import DSparkConfig, SpeculativeConfig
    from atom.model_engine.per_request_state import StateRebuild
    from tests.test_draft_kv_dtype import _llama

    monkeypatch.setattr(SpeculativeConfig, "_resolve_synthetic_acceptance", lambda s: 0)
    draft = PretrainedConfig(
        architectures=["DSparkMiniMaxDraftModel"],
        model_type="minimax_m3",
        dspark_target_layer_ids=[1, 2],
        dspark_noise_token_id=0,
        sliding_window=4096,
        num_key_value_heads=4,
    )
    spec = SpeculativeConfig(
        method="dspark",
        model="draft",
        num_speculative_tokens=7,
        draft_model_hf_config=draft,
    )
    config = _llama(
        monkeypatch,
        speculative_config=spec,
        dspark=DSparkConfig(draft_window_state=on),
    )
    # Standalone: the plain ring, no late-anchor blocks.
    ring = dw.DraftWindow(
        window=4096,
        read_page=16,
        lookahead=14,
        block_size=config.kv_cache_block_size,
    )
    rebuild = StateRebuild(ring.ring_tokens, 4096, ring.late_anchor_tokens)
    assert config.state_rebuild == (rebuild if on else None)


@pytest.mark.parametrize("model_type", sorted(STATE_MODEL_TYPES))
def test_a_target_holding_its_own_state_rebuilds_none(model_type):
    """A fresh slot holds none of the target's history."""
    config = _config(model_type=model_type)
    assert dw.draft_window(config) == M31
    assert state_rebuild(config) is None


def test_the_draft_keeps_its_pages_by_default():
    config = _config(on=False)
    assert dw.draft_window(config) is None and dw.windowed_draft(config) == M31


@pytest.mark.parametrize(
    "config",
    [_config(arch="K3DSparkModel"), _config(window=0), _config(arch=None)],
)
def test_other_drafts_have_no_window_and_refuse_one(config):
    assert dw.windowed_draft(config) is None
    assert "sliding-window DSpark draft" in dw.draft_window_refusal(config)


def test_a_kimi_target_keeps_the_released_k31_window_in_its_kda_slot():
    """The one ring per deployment: a Kimi target hosts the K3.1 draft's window
    in its KDA state slot (`dspark_window_ring`), so it refuses to keep it as
    the draft's own state; the KDA-slot ring yields to a draft-owned one."""
    from atom.spec_decode.dspark_window_ring import dspark_window_ring

    config = _config(arch="K3DSparkGQASWAModel", window=2048, model_type="kimi_linear")
    assert dw.windowed_draft(config) is not None
    assert "KDA state slot" in dw.draft_window_refusal(config)
    assert dspark_window_ring(config) is None  # draft_window_state on: it yields


def test_rapidserve_is_refused():
    """RapidServe takes no copy checkpoint, which a ring is."""
    config = _config()
    config.enable_rapidserve = True
    assert "RapidServe" in dw.draft_window_refusal(config)


LMCACHE = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
STORE = {"kv_connector": "mooncake_store", "kv_role": "offload"}
PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


def _transferring(kv_transfer_config):
    config = _config()
    config.kv_transfer_config = kv_transfer_config
    return config


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        LMCACHE,
        {"kv_connector": "lmcache_mp", "kv_role": "offload"},
        {"kv_connector": "multi", "connectors": [PRODUCER, LMCACHE]},
    ],
    ids=["lmcache_offload", "lmcache_mp", "multi-mooncake-lmcache"],
)
def test_an_offload_tier_with_no_window_state_is_refused(kv_transfer_config):
    """LMCache keeps no ring and bounds no hit by one: a hit would come back
    without its window."""
    refusal = dw.draft_window_refusal(_transferring(kv_transfer_config))
    assert "LMCache" in refusal


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        {"kv_connector": "moriio", "kv_role": "kv_producer"},
        {"kv_role": "kv_consumer"},
        {
            "kv_connector": "multi",
            "connectors": [{"kv_connector": "moriio", "kv_role": "kv_producer"}, STORE],
        },
    ],
    ids=["moriio", "default-backend", "multi-moriio-store"],
)
def test_a_pd_transport_that_does_not_move_the_ring_is_refused(kv_transfer_config):
    """Only Mooncake moves the ring, as a slot region; MoRIIO, the default P/D
    backend, would register the ring's views as block-indexed caches."""
    refusal = dw.draft_window_refusal(_transferring(kv_transfer_config))
    assert "P/D over moriio" in refusal


@pytest.mark.parametrize(
    "kv_transfer_config",
    [{}, STORE, PRODUCER, {"kv_connector": "multi", "connectors": [PRODUCER, STORE]}],
    ids=["none", "mooncake_store", "mooncake", "multi-mooncake-store"],
)
def test_the_store_or_no_offload_tier_keeps_the_window(kv_transfer_config):
    assert dw.draft_window_refusal(_transferring(kv_transfer_config)) is None


def test_the_minimax_landing_keeps_the_window(monkeypatch):
    """The head-cut staging and landing move the PAGEs; the ring goes as slot
    regions beside them, in or out of a send process."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    monkeypatch.setenv("ATOM_PD_SEND_PROCESS", "1")
    assert dw.draft_window_refusal(_transferring(PRODUCER)) is None


@pytest.mark.parametrize(
    "kv_transfer_config,tp,refused",
    [(PRODUCER, 8, True), (PRODUCER, 4, False), ({}, 8, False), (STORE, 8, False)],
    ids=["pd-tp8", "pd-tp4", "agg-tp8", "store-tp8"],
)
def test_a_pd_tp_wider_than_the_drafts_kv_heads_is_refused(
    kv_transfer_config, tp, refused
):
    """TP8 over 4 draft KV heads replicates them; the ring's slot transfer cuts
    heads only, so a P/D role refuses it, agg and the Store do not."""
    config = _transferring(kv_transfer_config)
    config.tensor_parallel_size = tp
    refusal = dw.draft_window_refusal(config)
    assert (
        refusal is not None and "replicates the draft's 4 KV heads" in refusal
    ) == refused


@pytest.mark.parametrize("tp", [4, 8, 16])
def test_a_pd_dep_decode_keeps_the_window_at_any_tp(tp):
    """DP attention runs each engine at TP1 with every draft head, so a DEP8
    decode takes the producer's ring whole; only `-tp` is still 8 when the
    config is checked."""
    config = _transferring(PRODUCER)
    config.tensor_parallel_size = tp
    config.enable_dp_attention = True
    assert dw.draft_window_refusal(config) is None


def test_the_config_refuses_a_window_it_cannot_keep_at_startup():
    from atom.config import DSparkConfig

    config = _transferring(LMCACHE)
    dspark = DSparkConfig.from_dict({"draft_window_state": True})
    with pytest.raises(ValueError, match="draft_window_state: an offload tier"):
        dspark.validate_draft_window(config)
    DSparkConfig().validate_draft_window(config)  # off: nothing to refuse
