# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A sliding-window draft's ring (`draft_window.py`) and its builder."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.sub_pool_spec import Pool
from atom.spec_decode import draft_window as dw
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS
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


def _pool():
    return MhaKvPool(
        layers=2,
        block_size=BLOCK,
        num_kv_heads=1,
        head_dim=16,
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
    """The table a step used to build on the host: entry 1 + s * ring + j % ring."""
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
    }
    return SimpleNamespace(
        config=SimpleNamespace(decode_context_parallel_size=1, max_num_seqs=max_bs),
        device=torch.device("cpu"),
        block_size=BLOCK,
        forward_vars=forward_vars,
        h2d_groups={DRAFT_STATE_GROUP: _Group()},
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


def test_a_step_publishes_the_ring_table_and_each_rows_ring_slot():
    runner = _runner()
    builder = _builder(runner)
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    builder.declare_step_buffers(runner.forward_vars)
    var = runner.forward_vars
    # Two requests in slots 2 and 0: 6 rows ending at 100, 3 rows ending at 10.
    positions = [94, 95, 96, 97, 98, 99, 7, 8, 9, 0]
    rows = [0, 0, 0, 0, 0, 0, 1, 1, 1, -1]
    var["positions"].np[: len(positions)] = positions
    var["batch_id_per_q_token"].np[: len(rows)] = rows
    batch = SimpleNamespace(state_rows=[0, 1], state_slots_committed=[2, 0])
    builder.stage_step(batch, running_bs=3, running_tokens=len(positions))

    table = var["draft_block_tables"].numpy()
    assert (table[:3] == _host_table([2, 0, -1], table.shape[1])).all()
    slots = var["draft_ring_slots"].np[: len(positions)]
    expected = WINDOW.context_slots(
        np.array(positions), np.array(rows), np.array([100, 10, 0]), np.array([2, 0])
    )
    assert (slots == expected).all() and slots[-1] == -1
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
    var["batch_id_per_q_token"].np[:4] = [0, 1, 2, 3]
    var["positions"].np[:4] = [5, 6, 7, 8]
    first = SimpleNamespace(state_rows=[0, 1, 2, 3], state_slots_committed=[0, 1, 2, 1])
    builder.stage_step(first, running_bs=4, running_tokens=4)
    cols = var["draft_block_tables"].shape[1]
    assert (var["draft_block_tables"].numpy() == _host_table([0, 1, 2, 1], cols)).all()
    # A smaller batch, reordered: rows 0-1 are rebuilt, rows 2-3 keep the last step's.
    second = SimpleNamespace(state_rows=[1], state_slots_committed=[2])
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
    rows = [0, 0, 1, 1, 2, 2]
    var["positions"].np[: len(positions)] = positions
    var["batch_id_per_q_token"].np[: len(rows)] = rows
    batch = SimpleNamespace(state_rows=[0, 2], state_slots_committed=[2, 0])
    builder.stage_step(batch, running_bs=3, running_tokens=len(positions))

    table = var["draft_block_tables"].numpy()
    assert not table[1].any() and table[2, 0] == 1
    slots = var["draft_ring_slots"].np[: len(positions)]
    expected = WINDOW.context_slots(
        np.array(positions),
        np.array([0, 0, -1, -1, 2, 2]),
        np.array([100, 0, 10]),
        np.array([2, -1, 0]),
    )
    assert (slots == expected).all() and (slots[2:4] == -1).all()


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
    target.merge_pages(tensors)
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
    builder.slot_regions()
    builder.invalidate_pool_rows()
    assert builder._target_regions_cache is None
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


def test_the_m31_ring():
    assert M31.read_tokens == 4126
    assert M31.ring_blocks == 33


def test_a_rings_start_and_the_null_entry():
    assert M31.ring_starts(np.array([0, 2, -1])).tolist() == [1, 1 + 2 * 33, 0]


def test_a_window_holds_distinct_entries():
    table = _host_table([3], 200, M31)[0]
    span = M31.ring_blocks
    for first in range(200 - span):
        assert len(set(table[first : first + span])) == span


def _sequences_for(ends, lengths):
    """Rows of a step: each request's last `length` positions up to `end`."""
    positions, row_seq = [], []
    for seq, (end, length) in enumerate(zip(ends, lengths)):
        positions += list(range(end - length, end))
        row_seq += [seq] * length
    return np.array(positions), np.array(row_seq)


def test_context_slots_drop_rows_below_the_ring_and_padding():
    ends = np.array([10_000, 300])
    positions, row_seq = _sequences_for(ends, [6_000, 300])
    positions = np.append(positions, 0)
    row_seq = np.append(row_seq, -1)
    slots = M31.context_slots(positions, row_seq, ends, np.array([0, 1]))
    first = slots[:6_000]
    kept = first >= 0
    assert kept.sum() == M31.ring_tokens
    assert positions[:6_000][kept].min() == 10_000 - M31.ring_tokens
    # Every kept row of one launch lands on its own slot.
    assert len(set(first[kept])) == kept.sum()
    assert (slots[6_000:6_300] >= 0).all()
    assert slots[-1] == -1


def test_a_kept_row_lands_at_its_block_and_offset():
    slots = M31.context_slots(
        np.array([4_500]), np.array([0]), np.array([4_501]), np.array([1])
    )
    block = 1 + 33 + (4_500 // 128) % 33
    assert slots[0] == block * 128 + 4_500 % 128


def test_context_slots_match_the_host_tables_entries():
    """The slots without a table: the entry the old host table held for each row,
    a slot -1 request's on the null entry."""
    rng = np.random.default_rng(0)
    slots = rng.permutation(64)[:24]
    slots[0] = -1
    ends = rng.integers(1, 200_000, size=24)
    positions, row_seq = _sequences_for(ends, np.minimum(ends, 300))
    got = M31.context_slots(positions, row_seq, ends, slots)
    table = _host_table(slots, -(-200_000 // 128), M31)
    blocks = table[row_seq, positions // 128]
    keep = positions >= ends[row_seq] - M31.ring_tokens
    assert (got == np.where(keep, blocks * 128 + positions % 128, -1)).all()


def _config(arch="DSparkMiniMaxDraftModel", window=4096, *, on=True):
    """An M3.1 TP1 config with a DSpark draft; ``on``: `draft_window_state`."""
    draft = SimpleNamespace(architectures=[arch], sliding_window=window)
    spec = SimpleNamespace(draft_model_hf_config=draft, num_speculative_tokens=7)
    return SimpleNamespace(
        speculative_config=spec,
        kv_cache_block_size=128,
        dspark=SimpleNamespace(draft_window_state=on),
        enable_rapidserve=False,
        kv_transfer_config={},
        decode_context_parallel_size=1,
        hf_config=SimpleNamespace(architectures=["MiniMaxM3ForCausalLM"]),
    )


def test_the_m31_draft_keeps_its_window_as_state_when_asked():
    assert dw.draft_window(_config()) == M31
    assert dw.draft_window_refusal(_config()) is None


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
    [{}, STORE, PRODUCER, {"kv_connector": "multi", "connectors": [PRODUCER, STORE]}],
    ids=["none", "mooncake_store", "mooncake", "multi-mooncake-store"],
)
def test_the_store_or_no_offload_tier_keeps_the_window(kv_transfer_config):
    assert dw.draft_window_refusal(_transferring(kv_transfer_config)) is None


def test_the_minimax_landing_is_refused(monkeypatch):
    """The head-cut staging and landing move PAGE units only."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    assert "ATOM_PD_MINIMAX_LANDING" in dw.draft_window_refusal(
        _transferring(PRODUCER)
    )


def test_the_config_refuses_a_window_it_cannot_keep_at_startup():
    from atom.config import DSparkConfig

    config = _transferring(LMCACHE)
    dspark = DSparkConfig.from_dict({"draft_window_state": True})
    with pytest.raises(ValueError, match="draft_window_state: an offload tier"):
        dspark.validate_draft_window(config)
    DSparkConfig().validate_draft_window(config)  # off: nothing to refuse
