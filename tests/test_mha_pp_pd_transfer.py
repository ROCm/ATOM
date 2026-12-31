# SPDX-License-Identifier: MIT
"""MHA KV from a PP prefill (TP1 stages) into a TP-sharded decode, byte by byte.

Drives the real Mooncake descriptor builder over host buffers, so a wrong
region or head offset shows up as a wrong byte. Unit layout and pairing alone
are in `test_page_unit_layout.py`, which needs no aiter.
"""

import msgpack
import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.kv_transfer.disaggregation.page_region import page_region
from atom.kv_transfer.disaggregation.types import PageUnitSpec
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.entry_arena import EntryField
from atom.model_ops.attentions.pool_layout.pool_rows import KvGeometry
from tests.test_page_unit_layout import (
    BLOCK,
    HEAD_DIM,
    LAYERS,
    MTP,
    SPARSE,
    stage_layers,
    stage_pages,
)

# The connector and the attention backend import aiter; the CPU job loads
# them against the stand-ins.
with atom_without_aiter() as load:
    mc = load("atom.kv_transfer.disaggregation.mooncake.mooncake_connector")
    aiter_attention = load("atom.model_ops.attentions.aiter_attention")
    attention_mha = load("atom.model_ops.attention_mha")
    sparse_attn = load("atom.model_ops.minimax_m3.sparse_attn")
PagedAttentionImpl = attention_mha.PagedAttentionImpl
SparseMHAPagedAttentionImpl = attention_mha.SparseMHAPagedAttentionImpl


class _Memory:
    """Host buffers at disjoint fake addresses, written by a fake RDMA."""

    def __init__(self):
        self.buffers, self.next = [], 1 << 40
        self.writes = 0

    def add(self, nbytes, fill):
        buf = np.zeros(nbytes, np.uint8)
        if fill:
            rng = np.random.default_rng(nbytes + len(self.buffers))
            buf[:] = rng.integers(0, 256, nbytes, np.uint8)
        self.buffers.append((self.next, buf))
        self.next += 1 << 32
        return self.buffers[-1][0]

    def at(self, addr, n):
        for base, buf in self.buffers:
            if base <= addr and addr + n <= base + buf.size:
                return buf[addr - base : addr - base + n]
        raise AssertionError(hex(addr))

    def write(self, srcs, dsts, sizes):
        assert len(srcs) <= 7  # Flushes mid-region on the head-cut path too.
        self.writes += 1
        for s, d, n in zip(srcs, dsts, sizes):
            self.at(d, n)[:] = self.at(s, n)


def _producer(pages, mem, heads, partition, rank, monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, partition)))
    producer = object.__new__(mc.MooncakeConnector)
    bases = [mem.add(4 * p.region.unit_bytes, True) for p in pages]
    producer.__dict__.update(
        kv_caches_base_addr=bases,
        _block_regions=[(b, p.region.unit_bytes) for b, p in zip(bases, pages)],
        _per_block_bytes_list=[p.region.unit_bytes for p in pages],
        _block_region_roles=[p.region.semantic_role for p in pages],
        _block_head_major_runs=tuple(p.head_major_runs for p in pages),
        _block_unit_specs=(
            mc._pack_unit_layout(pages) and tuple(p.unit_spec for p in pages)
        ),
        _block_region_consumer_indices=None,
        _slot_region_consumer_indices=None,
        _slot_region_tp_segments=None,
        _slot_region_tp_replicated=None,
        _unit_plans={},
        _slot_regions=[],
        _swa_block_regions=[],
        _gather_slot=None,
        _fp4_index_layout=False,
        _num_local_layers=len(pages),
        tp_size=4 // heads,
        dcp_size=1,
        pp_size=len(partition),
        pp_rank=rank,
        num_hidden_layers=LAYERS,
        _start_layer=sum(partition[:rank]),
        block_size=BLOCK,
        _kv_staging=None,
        _MAX_RDMA_ENTRIES_PER_BATCH=7,
        _rdma_write=lambda target, s, d, n, *a, **k: mem.write(s, d, n) or True,
    )
    return producer


def _request(theirs, bases, rank):
    request = {
        "consumer_base_addrs": bases,
        "consumer_region_roles": [p.region.semantic_role for p in theirs],
        "consumer_block_bpb": [p.region.unit_bytes for p in theirs],
        "consumer_unit_layout": mc._pack_unit_layout(theirs),
        "consumer_tp_size": 4,
        "consumer_tp_rank": rank,
    }
    # The producer receives what the wire carries, not our dataclasses.
    return msgpack.loads(msgpack.dumps(request))


def _slot_request(request):
    """A state-slot consumer's request: its PAGE bases under the slot key."""
    request.update(
        consumer_block_base_addrs=request.pop("consumer_base_addrs"),
        consumer_slot_base_addrs=[],
        consumer_slot_bps=[],
        dst_slot_index=0,
    )
    return request


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("rank, partition", [(0, (2, 2, 2, 2)), (3, (3, 2, 2, 1))])
@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("slot", [False, True])
def test_stage_fills_each_tp4_rank_with_its_head(
    heads, rank, partition, draft, slot, monkeypatch
):
    """`heads` 4 is a TP1 stage, cut by head; 1 is a TP4 stage, copied whole.
    The last stage also holds the MTP row and, with `draft`, a draft pool.
    With `slot` the request also carries per-request state (a draft window)."""
    mem, src_ids, dst_ids = _Memory(), [3, 1], [0, 2]
    theirs = stage_pages([*range(LAYERS), MTP], 1, draft=draft)
    layers, _, _ = stage_layers(partition, rank)
    last = rank == len(partition) - 1
    ours = stage_pages(layers, heads, draft=draft and last)
    producer = _producer(ours, mem, heads, partition, rank, monkeypatch)
    consumers = []
    for consumer_rank in range(4):
        bases = [mem.add(4 * p.region.unit_bytes, False) for p in theirs]
        consumers.append({p.unit_spec: (b, p) for p, b in zip(theirs, bases)})
        request = _request(theirs, bases, consumer_rank)
        if slot:
            assert producer._execute_block_slot_transfer(
                _slot_request(request),
                "consumer",
                src_ids,
                dst_ids,
                {"slot_index": 0},
                f"req-{consumer_rank}",
            )
        else:
            assert producer._execute_block_transfer(
                request, "consumer", src_ids, dst_ids, f"req-{consumer_rank}"
            )
    for page, base in zip(ours, producer.kv_caches_base_addr):
        src = mem.at(base, 4 * page.region.unit_bytes).reshape(4, -1)
        runs = page.head_major_runs
        for consumer_rank, regions in enumerate(consumers):
            dst_base, dst_page = regions[page.unit_spec]
            dst = mem.at(dst_base, 4 * dst_page.region.unit_bytes).reshape(4, -1)
            for s, d in zip(src_ids, dst_ids):
                want = src[s]
                if runs is not None and heads > 1:
                    want = want.reshape(len(runs[1]), heads, -1)[:, consumer_rank]
                assert np.array_equal(dst[d], want.ravel()), page.unit_spec
            assert not dst[[1, 3]].any()
    held = {p.unit_spec for p in ours}
    for regions in consumers:
        for spec, (base, page) in regions.items():
            if spec not in held:
                assert not mem.at(base, 4 * page.region.unit_bytes).any()
    assert len(producer._unit_plans) == 4  # one plan per consumer rank


@pytest.mark.parametrize("slot", [False, True])
def test_a_split_region_is_written_once_at_its_rank_row(slot, monkeypatch):
    """A consumer rank that holds only its part of the index cache gets block
    `b` at row `b // P`, on rank `b % P` alone; its KV regions get every block
    at `b`. With `slot`, the path a draft window ring takes."""
    mem, src_ids, dst_ids, splits, units = _Memory(), [3, 1, 2], [5, 2, 1], 4, 8
    pages = stage_pages([*range(LAYERS), MTP], 1)
    producer = _producer(pages, mem, 1, (LAYERS,), 0, monkeypatch)
    for rank in range(splits):
        bases = [mem.add(units * p.region.unit_bytes, False) for p in pages]
        request = _request(pages, bases, rank)
        request["consumer_region_splits"] = [
            [splits, rank] if p.unit_spec.field == "index" else None for p in pages
        ]
        if slot:
            assert producer._execute_block_slot_transfer(
                _slot_request(request),
                "consumer",
                src_ids,
                dst_ids,
                {"slot_index": 0},
                f"req-{rank}",
            )
        else:
            assert producer._execute_block_transfer(
                request, "consumer", src_ids, dst_ids, f"req-{rank}"
            )
        fields = set()
        for page, src_base, dst_base in zip(pages, producer.kv_caches_base_addr, bases):
            size = page.region.unit_bytes
            src = mem.at(src_base, 4 * size).reshape(4, -1)
            want = np.zeros((units, size), np.uint8)
            fields.add(page.unit_spec.field)
            for s, d in zip(src_ids, dst_ids):
                if page.unit_spec.field != "index":
                    want[d] = src[s]
                elif d % splits == rank:
                    want[d // splits] = src[s]
            dst = mem.at(dst_base, units * size).reshape(units, -1)
            assert np.array_equal(dst, want), (rank, page.unit_spec)
        assert "index" in fields and len(fields) > 1


def test_equal_tp_pairs_named_widths_after_the_wire(monkeypatch):
    # One spelling on both ends, still equal once msgpack turned its tuples to lists.
    page = page_region(
        torch.zeros(4, 24, dtype=torch.uint8),
        semantic_role="kv",
        head_major_runs=(1, (8, 4, 8, 4)),
        unit_spec=PageUnitSpec("mha", "kv", 0, 1, "torch.uint8"),
    )
    producer = _producer([page], _Memory(), 1, (1,), 0, monkeypatch)
    layout = msgpack.loads(mc._pack_unit_layout([page]))
    plan = producer._unit_plan(layout, 4, 2, 1)
    assert (plan.cmap, plan.cuts) == ([0], None)


def _refused(producer, request, mem, match, slot=False):
    with pytest.raises((RuntimeError, NotImplementedError), match=match):
        if slot:
            request.update(
                consumer_block_base_addrs=request["consumer_base_addrs"],
                consumer_slot_base_addrs=[],
                consumer_slot_bps=[],
                dst_slot_index=0,
            )
            producer._execute_block_slot_transfer(
                request, "consumer", [0], [0], {"slot_index": 0}, "slot"
            )
        else:
            producer._execute_block_transfer(request, "consumer", [0], [0], "bad")
    assert mem.writes == 0


@pytest.mark.parametrize(
    "consumer, rank, match",
    [
        ("no_layout", 3, "names no PAGE units"),
        ("other_index_format", 2, "unit format mismatch"),  # holds layer 6's keys
        ("draft_only_there", 3, "not held here"),
        ("fewer_regions", 3, "names .* units for"),
    ],
)
def test_incompatible_consumer_is_refused_before_any_write(
    consumer, rank, match, monkeypatch
):
    mem = _Memory()
    layers, _, _ = stage_layers((3, 2, 2, 1), rank)
    producer = _producer(
        stage_pages(layers, 4), mem, 4, (3, 2, 2, 1), rank, monkeypatch
    )
    index = (64, torch.bfloat16) if consumer == "other_index_format" else None
    theirs = stage_pages(
        [*range(LAYERS), MTP],
        1,
        draft=consumer == "draft_only_there",
        **({"index": index} if index else {}),
    )
    request = _request(
        theirs, [mem.add(4 * p.region.unit_bytes, False) for p in theirs], 0
    )
    if consumer == "no_layout":
        del request["consumer_unit_layout"]
    if consumer == "fewer_regions":
        request["consumer_base_addrs"].pop()
    _refused(producer, request, mem, match)


@pytest.mark.parametrize("slot", [False, True])
def test_a_producer_that_may_not_cut_heads_is_refused(slot, monkeypatch):
    """Consumer rank `c` pulls from producer rank `c % P`, which holds other
    heads than `c` keeps, so only a TP1 producer may cut."""
    mem = _Memory()
    layers, _, _ = stage_layers((2, 2, 2, 2), 0)
    producer = _producer(stage_pages(layers, 2), mem, 2, (2, 2, 2, 2), 0, monkeypatch)
    theirs = stage_pages([*range(LAYERS), MTP], 1)
    request = _request(
        theirs, [mem.add(4 * p.region.unit_bytes, False) for p in theirs], 0
    )
    _refused(producer, request, mem, "needs a TP1 producer", slot)


def test_a_head_cut_with_slots_no_segment_cuts_is_refused(monkeypatch):
    """GDN hybrids' state slots are TP-sharded without segments: a TP1 slot
    cannot be cut for a TP4 consumer, so nothing is written."""
    mem = _Memory()
    layers, _, _ = stage_layers((2, 2, 2, 2), 1)
    producer = _producer(stage_pages(layers, 4), mem, 4, (2, 2, 2, 2), 1, monkeypatch)
    producer._slot_regions = [(mem.add(4096, True), 1024)]
    producer._slot_region_consumer_indices = [0]
    theirs = stage_pages([*range(LAYERS), MTP], 1)
    request = _request(
        theirs, [mem.add(4 * p.region.unit_bytes, False) for p in theirs], 0
    )
    with pytest.raises(RuntimeError, match="State slot size mismatch"):
        request = _slot_request(request)
        request.update(consumer_slot_base_addrs=[mem.add(1024, False)])
        request.update(consumer_slot_bps=[256])
        producer._execute_block_slot_transfer(
            request, "consumer", [0], [0], {"slot_index": 0}, "slot"
        )
    assert mem.writes == 0


def test_an_fp4_layout_is_checked_before_head_cut_pages_go_out(monkeypatch):
    """The slot path refuses an FP4 consumer naming no region roles before
    its head-cut PAGEs are written, not after."""
    mem = _Memory()
    layers, _, _ = stage_layers((2, 2, 2, 2), 1)
    producer = _producer(stage_pages(layers, 4), mem, 4, (2, 2, 2, 2), 1, monkeypatch)
    producer._fp4_index_layout = True
    theirs = stage_pages([*range(LAYERS), MTP], 1)
    request = _slot_request(
        _request(theirs, [mem.add(4 * p.region.unit_bytes, False) for p in theirs], 0)
    )
    request["consumer_block_base_addrs_fp4"] = request.pop("consumer_block_base_addrs")
    del request["consumer_region_roles"]
    with pytest.raises(RuntimeError, match="advertise region roles"):
        producer._execute_block_slot_transfer(
            request, "consumer", [0], [0], {"slot_index": 0}, "slot"
        )
    assert mem.writes == 0


class _Layer:
    """An attention module as the backend walks it, with its real impl class."""

    def __init__(self, layer_num):
        self.layer_num = layer_num
        impl = (
            SparseMHAPagedAttentionImpl if layer_num in SPARSE else PagedAttentionImpl
        )
        self.impl = object.__new__(impl)


def test_the_backend_views_sparse_layers_as_the_sparse_writer_lays_heads_out():
    modules = [_Layer(n) for n in (5, 6)]  # a stage: one dense, one sparse layer
    pool = MhaKvPool(
        layers=2,
        block_size=BLOCK,
        num_kv_heads=4,
        head_dim=HEAD_DIM,
        kv_dtype=torch.float8_e4m3fn,
        extra_fields=[EntryField("index", 1, (BLOCK * 128,), torch.uint8)],
    )
    pool.allocate(4, "cpu")
    builder = object.__new__(aiter_attention.AiterAttentionMetadataBuilder)
    builder.kv_pools = {KvGeometry(4, HEAD_DIM): pool}
    builder._pool_rows = {
        KvGeometry(4, HEAD_DIM): {m: row for row, m in enumerate(modules)},
        aiter_attention.INDEX_ROWS: {modules[1]: 0},
    }
    builder.block_size, builder.block_ratio = BLOCK, 1
    builder._index_cache_spec = lambda entry_tokens: aiter_attention._IndexCacheSpec(
        1, (BLOCK * 128,), torch.float8_e4m3fn, (-1, BLOCK, 128)
    )
    pages = builder.get_kv_transfer_tensors().pages
    by_unit = {(p.unit_spec.field, p.unit_spec.layer): p for p in pages}
    assert by_unit["k", 5].head_major_runs == (4, (BLOCK * HEAD_DIM,))
    assert by_unit["index", 6].head_major_runs is None
    views = sparse_attn.to_page16_shuffle(*pool.kv_views(1), *pool.scale_views(1))
    for view in views:
        for head in range(4):
            view.view(torch.uint8)[:, head].fill_(head + 1)
    for field in ("k", "v", "k_scale", "v_scale"):
        page = by_unit[field, 6]
        heads, widths = page.head_major_runs
        runs = len(widths)
        assert runs == BLOCK // sparse_attn.ASM_PAGE_SIZE
        unit = page.view[2].view(runs, heads, -1)
        for head in range(heads):
            assert torch.all(unit[:, head] == head + 1)


def _mla_target_with_mha_draft(heads):
    """An MLA target names no units; its paged MHA (EAGLE3) draft does."""
    pool = MhaKvPool(
        layers=1,
        block_size=BLOCK,
        num_kv_heads=heads,
        head_dim=HEAD_DIM,
        kv_dtype=torch.bfloat16,
    )
    pool.allocate(4, "cpu")
    mla = page_region(torch.zeros(4, 576, dtype=torch.uint8), semantic_role="mla.kv")
    return [mla, *pool.transfer_pages("draft", "draft", [LAYERS + 1])]


@pytest.mark.parametrize("heads", [1, 4])
def test_an_mla_target_with_an_mha_draft_moves_by_position(heads, monkeypatch):
    """Same TP copies every region whole, as on main; another TP is refused
    rather than handing consumer rank c producer rank c % P's draft heads."""
    mem = _Memory()
    ours = _mla_target_with_mha_draft(heads)
    assert mc._pack_unit_layout(ours) is None
    producer = _producer(ours, mem, heads, (1,), 0, monkeypatch)
    theirs = _mla_target_with_mha_draft(1)
    bases = [mem.add(4 * p.region.unit_bytes, False) for p in theirs]
    request = _request(theirs, bases, 0)
    if heads == 4:  # a TP1 producer, a TP4 consumer
        _refused(producer, request, mem, "split by KV head")
        return
    assert producer._execute_block_transfer(request, "consumer", [2], [1], "mixed")
    for page, src_base, dst_base in zip(ours, producer.kv_caches_base_addr, bases):
        n = page.region.unit_bytes
        assert np.array_equal(
            mem.at(dst_base + n, n), mem.at(src_base + 2 * n, n)
        ), page.region.semantic_role
