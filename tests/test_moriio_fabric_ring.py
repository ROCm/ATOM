# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1's DSpark draft window kept as per-request state
(``--dspark-config '{"draft_window_state": true}'``) over MoRIIO fabric: the
ring moves whole with each push.

The deployment: a PP2 x TP1 prefill (the drafter, and so the ring, on stage 1
only) pushing into DP x TP1 decode ranks, each holding a ring of its own. The
ring is carved from the one fabric allocation the connector registers, past
the PAGE regions: the runner sizes that allocation for it and hands its tail
to the window's builder (`ModelRunner._carve_paged_pool`,
`_allocate_per_req_state`), here on a CPU stand-in for `allocate_fabric_pool`.

- Registration: the ring's 20 slot regions (k, v, k_scale, v_scale of 5 draft
  layers) are kept and published beside the PAGE table, on the one
  descriptor; a ring outside the allocation or over a PAGE region, reverse
  indexed or placed elsewhere in a peer's list is refused, as SWA rings and
  state tensors still are. A rank without the ring publishes what it did.
- Handshake: equal slot tables pair; another count, unit, role or layout is
  refused, as is a ring into a decode without one and a last stage without
  one into a decode with one; stage 0 without one feeds a decode with one.
- Push: stage 1's push carries exactly the 20 ring segments, slot to slot, in
  the batch of its pages; stage 0's is the push it was. Byte exact through the
  views the draft reads, each byte once, nothing else touched; also when an
  incremental push leaves held blocks out. Slots and TP refused before
  anything is posted; a decode with the ring asks for no push without slots.
- ATOM_MORIIO_TRANSFER_STATS and ATOM_MORIIO_VERIFY count and compare it.
- The decode's scheduler: a ring request skips held blocks even with PAGE
  checkpoints; other states keep their rule.

CPU only, on the aiter stand-ins, like `test_moriio_pp_fabric.py`.
"""

from __future__ import annotations

import types
from functools import partial
from unittest import mock

import msgpack
import msgspec
import numpy as np
import pytest
import test_moriio_pp_fabric as pp_fabric
import torch
from aiter_stub import atom_under_stubs
from test_moriio_fabric import (
    BLOCK,
    M31_DRAFT_LAYERS,
    M31_HEAD_DIM,
    M31_INDEX_DIM,
    M31_KV_HEADS,
    M31_LAYERS,
    ROOT,
    _DraftKVBinding,
    as_bytes,
    fabric_connector,
    handshake,
    kv_config,
)
from test_moriio_pp_fabric import _SparseAttention, prepare_consumer
from torch import nn

write_path = pp_fabric.write_path

PARTITION = (30, 30)  # PP2 x TP1, as the prefill runs M3.1
SLOTS_P, SLOTS_D = 3, 2  # each end sizes its rings apart
BLOCKS_P, BLOCKS_D = 7, 9
SRC, DST = [5, 6, 2, 0], [3, 4, 8, 1]
SRC_SLOT, DST_SLOT = 2, 1
RING_REGIONS = 4 * M31_DRAFT_LAYERS  # k, v and their fp32 scales a layer


@pytest.fixture(scope="module")
def stack():
    with atom_under_stubs() as load:
        aiter = load("aiter")
        aiter.dtypes.d_dtypes.update(
            fp8=torch.float8_e4m3fn, bf16=torch.bfloat16, fp32=torch.float32
        )
        window = load("atom.spec_decode.draft_window")
        yield types.SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            attn=load("atom.model_ops.attentions.aiter_attention"),
            window_state=load("atom.spec_decode.draft_window_state"),
            conn=load("atom.kv_transfer.disaggregation.moriio.moriio_connector"),
            fabric=load("atom.kv_transfer.disaggregation.moriio.fabric"),
            common=load("atom.kv_transfer.disaggregation.moriio.moriio_common"),
            plan_pools=load(
                "atom.model_ops.attentions.pool_layout.sub_pool_spec"
            ).plan_pools,
            # M3.1's: a 4,096-row window read from 16-token pages, K = 7.
            window=window.DraftWindow(
                window=4096, read_page=16, lookahead=14, block_size=BLOCK
            ),
        )


@pytest.fixture(autouse=True)
def _device():
    with mock.patch("torch.cuda.current_device", lambda: 0):
        yield


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    """The rings are copied a few MiB a segment, which intra-op threads only
    slow down (on a busy host, by tens of ms a copy)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def window_rank(stack, layers, *, ring, blocks, slots, role):
    """One TP1 rank's pools under ``draft_window_state``: the M3 builder's
    NVFP4 K/V and FP4 index of target ``layers``, and with ``ring`` the
    draft's window ring of ``slots`` slots, which the runner carves from the
    same fabric allocation past the PAGE regions, as `allocate_kv_cache` backs
    them. Without it (a PP stage without the draft) the window's builder has
    no pool and publishes no slot region."""
    mr, attn = stack.runner, stack.attn
    hf = types.SimpleNamespace(
        text_config=types.SimpleNamespace(
            sparse_attention_config={"sparse_index_dim": M31_INDEX_DIM}
        )
    )
    draft_hf = types.SimpleNamespace(
        num_key_value_heads=M31_KV_HEADS, head_dim=M31_HEAD_DIM
    )
    runner = object.__new__(mr.ModelRunner)
    runner.config = types.SimpleNamespace(
        kv_transfer_config=kv_config(role),
        kv_cache_dtype="fp8",
        index_cache_dtype="v4g_fp4",  # M3_V4G_INDEX_DTYPE: payload + scale planes
        hf_config=hf,
        speculative_config=(
            types.SimpleNamespace(num_speculative_tokens=7) if ring else None
        ),
        decode_context_parallel_size=1,
    )
    runner.device = torch.device("cpu")
    runner.block_size = BLOCK
    runner.model = nn.ModuleList(_SparseAttention(i, M31_KV_HEADS) for i in layers)
    runner.drafter = (
        types.SimpleNamespace(
            model=nn.ModuleList(
                _DraftKVBinding(M31_LAYERS + i) for i in range(M31_DRAFT_LAYERS)
            )
        )
        if ring
        else None
    )
    builder = object.__new__(attn.AiterAttentionMetadataBuilder)
    builder.model_runner = runner
    builder.block_size = BLOCK
    builder.block_ratio = 1
    builder._has_sparse_attention = True
    builder._pool_rows = None
    builder.kv_pools = {}
    runner.attn_metadata_builder = builder
    make_pool = (
        partial(
            attn.AiterBackend.make_kv_pool,
            draft_hf,
            world_size=1,
            kv_dtype=torch.float8_e4m3fn,
        )
        if ring
        else None
    )
    window = stack.window_state.DraftWindowStateBuilder(runner, make_pool, stack.window)
    runner.draft_kv_builder = window
    # As the runner settles who holds the state (`_bind_draft_state`) and sizes
    # the pools for ``slots`` requests and ``blocks`` blocks.
    builder.state_owner = runner._draft_state_owner()
    plan = stack.plan_pools(runner._sub_pool_specs(), 1 << 40, slots)
    runner.pool_plan = plan.with_paged_entries(blocks)
    runner.state_runtime = types.SimpleNamespace(checkpoint_spec=None)
    made = []

    def cpu_fabric_pool(nbytes, device):
        # `allocate_fabric_pool` on a CPU tensor: zeroed, its range recorded.
        pool = torch.zeros(nbytes, dtype=torch.uint8)
        stack.fabric._pool_range = (pool.data_ptr(), pool.numel())
        made.append(pool)
        return pool

    with mock.patch.object(stack.conn, "allocate_fabric_pool", cpu_fabric_pool):
        # As ModelRunner.allocate_kv_cache backs them: the paged pools, in an
        # allocation that ends in the ring's region, then the per-request
        # state, which takes it.
        pool = runner._back_paged_pools(blocks)
        backing = runner._per_req_backing
        runner._allocate_per_req_state()
    assert len(made) == 1 and pool is made[0]
    assert (backing is not None) is ring
    # As ModelRunner.allocate_kv_cache puts them together.
    tt = builder.get_kv_transfer_tensors()
    tt.state_backend = window
    tt.merge_pages_and_slot_regions(window.get_kv_transfer_tensors())
    tt.set_block_count(blocks)
    return types.SimpleNamespace(
        runner=runner,
        window=window,
        tt=tt,
        pool=pool,
        pool_range=stack.fabric._pool_range,
        ring_start=None if backing is None else backing.data_ptr() - pool.data_ptr(),
    )


def fill(pool, seed):
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randint(0, 256, pool.shape, generator=generator, dtype=torch.uint8)
    pool.copy_(noise)


@pytest.fixture(scope="module")
def pd(stack):
    """P's two stages (the ring on stage 1) and two D ranks, random bytes."""
    p = partial(window_rank, stack, blocks=BLOCKS_P, slots=SLOTS_P, role="kv_producer")
    d = partial(window_rank, stack, blocks=BLOCKS_D, slots=SLOTS_D, role="kv_consumer")
    with mock.patch("torch.cuda.current_device", lambda: 0):
        stages = [
            p(range(PARTITION[0]), ring=False),
            p(range(PARTITION[0], M31_LAYERS), ring=True),
        ]
        ranks = [d(range(M31_LAYERS), ring=True) for _ in range(2)]
    for i, side in enumerate(stages + ranks):
        fill(side.pool, 300 + i)
    return types.SimpleNamespace(stages=stages, ranks=ranks)


def register(stack, conn, side):
    stack.fabric._pool_range = side.pool_range
    return conn._register_pages({}, side.tt, side.tt.num_blocks)


def window_connector(stack, side, *, producer, stage=None, verify=False):
    """A TP1 fabric connector registered on ``side``: P stage ``stage`` of
    ``PARTITION``, or (``stage`` None) a D rank. Returns it and its metadata."""
    conn = fabric_connector(stack, producer=producer)
    conn.tp_size, conn.tp_rank = 1, 0
    if stage is not None:
        conn.pp_size, conn.pp_rank = len(PARTITION), stage
        first = sum(PARTITION[:stage])
        last = stage == len(PARTITION) - 1
        conn._stage_layers = (first, None if last else first + PARTITION[stage])
    conn._config = types.SimpleNamespace(state_transfer_slots=0)
    conn._state_tensors = {}
    conn._verify_kv = verify
    meta = register(stack, conn, side)
    return conn, meta


def engine(rank):
    return f"decode:dp{rank}"


def connect(stack, producer, meta, rank=0):
    """`handshake`, the decode rank's metadata kept under its own engine id."""
    handshake(stack, producer, meta)
    remote = producer.remote_moriio_metadata
    remote[engine(rank)] = remote.pop("decode")


def push_request(**extra):
    request = {
        "transfer_id": 9,
        "decode_tp_size": 1,
        "decode_tp_rank": 0,
        "src_slot_index": SRC_SLOT,
        "dst_slot_index": DST_SLOT,
    }
    request.update(extra)
    return request


def post(conn, request, rank=0, src=SRC, dst=DST):
    """`_write_pages`, every batch posted; the posts it made."""
    conn.posted = []
    [push] = conn._write_pages(request, engine(rank), list(src), list(dst))
    while push.remaining:
        push.post_next()
    return conn.posted


def land(posted, src_pool, dst_pool, written):
    """Run the posted fabric batches on CPU pools, counting each byte."""
    for _session, l_offs, r_offs, sizes in posted:
        for lo, ro, n in zip(l_offs, r_offs, sizes):
            dst_pool[ro : ro + n] = src_pool[lo : lo + n]
            written[ro : ro + n] += 1


def ring_table(side):
    """``[(offset in the pool, bytes per slot, role)]`` of ``side``'s ring."""
    base = side.pool.data_ptr()
    return [
        (r.base_addr - base, r.unit_bytes, r.semantic_role)
        for r in side.tt.slot_regions
    ]


def ring_segments(p_side, d_side, src_slot=SRC_SLOT, dst_slot=DST_SLOT):
    """The 20 segments a push of the ring must carry, as posted."""
    return {
        (lo + src_slot * unit, ro + dst_slot * unit, unit)
        for (lo, unit, _), (ro, _, _) in zip(ring_table(p_side), ring_table(d_side))
    }


def block_mask(side, blocks):
    """Every byte of ``blocks`` in each PAGE region of ``side``'s pool."""
    mask = torch.zeros(side.pool.numel(), dtype=torch.bool)
    base = side.pool.data_ptr()
    for region in side.tt.block_regions:
        off = region.base_addr - base
        for b in blocks:
            mask[off + b * region.unit_bytes : off + (b + 1) * region.unit_bytes] = True
    return mask


def slot_mask(side, slot):
    """Every byte of ring slot ``slot`` of ``side``'s pool."""
    mask = torch.zeros(side.pool.numel(), dtype=torch.bool)
    for offset, unit, _ in ring_table(side):
        mask[offset + slot * unit : offset + (slot + 1) * unit] = True
    return mask


def draft_ring_views(window, slot, stack):
    """Every draft layer's K, V and scales of ring slot ``slot``, as the
    draft reads them (`kv_views` / `scale_views` of its ring pool)."""
    first = stack.window.first_entry(slot)
    rows = slice(first, first + stack.window.ring_blocks)
    pool = window.kv_pool
    return [
        view[rows]
        for layer in range(M31_DRAFT_LAYERS)
        for view in (*pool.kv_views(layer), *pool.scale_views(layer))
    ]


# ---------------------------------------------------------------------------
# The ring in the fabric pool, and its geometry
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_m31s_ring_is_20_slot_regions_past_the_page_regions(self, stack, pd):
        d = pd.ranks[0]
        regions = d.tt.slot_regions
        assert stack.window.ring_blocks == 33 and d.tt.num_slots == SLOTS_D
        assert len(regions) == RING_REGIONS
        roles = [r.semantic_role for r in regions]
        assert roles == [
            f"draft-ring:{field}.layer_{layer}"
            for field in ("k", "v", "k_scale", "v_scale")
            for layer in range(M31_DRAFT_LAYERS)
        ]
        # fp8 K/V of 4 heads x 128, fp32 scales a (head, token): a 128-token
        # entry each, 33 of them a slot.
        fields = [role.split(":")[1].split(".")[0] for role in roles]
        units = {field: r.unit_bytes for field, r in zip(fields, regions)}
        assert units == {
            "k": 33 * BLOCK * M31_KV_HEADS * M31_HEAD_DIM,
            "v": 33 * BLOCK * M31_KV_HEADS * M31_HEAD_DIM,
            "k_scale": 33 * BLOCK * M31_KV_HEADS * 4,
            "v_scale": 33 * BLOCK * M31_KV_HEADS * 4,
        }
        pages_end = max(r.base_addr + r.total_bytes for r in d.tt.block_regions)
        base, size = d.pool_range
        for region in regions:
            assert pages_end <= region.base_addr
            assert region.base_addr + region.total_bytes <= base + size

    def test_the_ring_is_registered_on_the_page_descriptor_and_published(
        self, stack, pd
    ):
        for side, stage in ((pd.stages[1], 1), (pd.ranks[0], None)):
            conn, meta = window_connector(
                stack, side, producer=stage is not None, stage=stage
            )
            # One descriptor, the whole allocation, ring included.
            assert stack.fabric.desc_size(conn._page_desc) == side.pool.numel()
            assert list(conn._slot_table) == ring_table(side)
            assert conn._num_state_slots == side.tt.num_slots
            assert conn._slot_layout == "dspark-window-v1:w4096r33"
            assert meta.slot_regions == [list(e) for e in ring_table(side)]
            assert meta.num_state_slots == side.tt.num_slots
            assert meta.slot_layout == "dspark-window-v1:w4096r33"
            # The PAGE table is the one without the ring.
            assert meta.page_regions == [list(e) for e in conn._page_regions]

    def test_a_rank_without_the_ring_publishes_what_it_did(self, stack, pd):
        conn, meta = window_connector(stack, pd.stages[0], producer=True, stage=0)
        assert conn._slot_table == () and conn._slot_layout is None
        wire = msgspec.msgpack.Encoder().encode(meta)
        for field in (b"slot_regions", b"slot_layout", b"num_state_slots"):
            assert field not in wire
        assert wire == msgspec.msgpack.Encoder().encode(
            stack.common.MoRIIOAgentMetadata(
                engine_id=meta.engine_id,
                agent_metadata=meta.agent_metadata,
                num_blocks=meta.num_blocks,
                block_len=meta.block_len,
                page_desc=meta.page_desc,
                page_regions=meta.page_regions,
                page_units=meta.page_units,
            )
        )

    def test_the_slot_table_round_trips_and_an_older_peer_reads_past_it(
        self, stack, pd
    ):
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        wire = msgspec.msgpack.Encoder().encode(meta)
        back = msgspec.msgpack.Decoder(stack.common.MoRIIOAgentMetadata).decode(wire)
        assert back.slot_regions == meta.slot_regions
        assert (back.num_state_slots, back.slot_layout) == (
            SLOTS_D,
            "dspark-window-v1:w4096r33",
        )

        class Older(msgspec.Struct, omit_defaults=True, dict=True, kw_only=True):
            """The metadata before the slot table."""

            engine_id: str
            agent_metadata: bytes
            num_blocks: int = 0
            page_desc: bytes | None = None
            page_regions: list[list] | None = None

        older = msgspec.msgpack.Decoder(Older).decode(wire)
        assert older.page_regions == meta.page_regions

    def refused(self, stack, side, tt, error, match, kv_caches=None):
        conn = fabric_connector(stack, producer=False)
        stack.fabric._pool_range = side.pool_range
        with pytest.raises(error, match=match):
            conn._register_pages(kv_caches or {}, tt, tt.num_blocks)

    def test_a_ring_outside_the_fabric_pool_is_refused(self, stack, pd):
        d = pd.ranks[0]
        # The ring in memory of its own, as the builder allocated it before.
        stray = torch.zeros(d.tt.slot_regions[0].total_bytes, dtype=torch.uint8)
        tt = with_ring(d.tt, first_at=stray.data_ptr())
        self.refused(stack, d, tt, ValueError, "registered KV allocation")

    def test_a_ring_over_a_page_region_is_refused(self, stack, pd):
        d = pd.ranks[0]
        tt = with_ring(d.tt, first_at=d.tt.block_regions[-1].base_addr)
        self.refused(stack, d, tt, ValueError, "overlap")

    def test_rings_that_cannot_move_whole_are_refused(self, stack, pd):
        d = pd.ranks[0]
        reverse = with_ring(d.tt, reverse=True)
        self.refused(stack, d, reverse, NotImplementedError, "reverse indexed")
        placed = with_ring(d.tt)
        placed.slot_region_consumer_indices = list(range(RING_REGIONS))[::-1]
        self.refused(stack, d, placed, NotImplementedError, "by position")
        counted = with_ring(d.tt)
        counted.num_slots += 1
        self.refused(stack, d, counted, ValueError, f"not {SLOTS_D + 1} slots")

    def test_other_per_request_state_is_still_refused(self, stack, pd):
        d = pd.ranks[0]
        swa = with_ring(d.tt)
        swa.swa_block_regions = list(d.tt.slot_regions[:1])
        match = "per-request state of its own"
        self.refused(stack, d, swa, NotImplementedError, match)
        state = {"layer_0": types.SimpleNamespace(per_request_state=True)}
        self.refused(stack, d, d.tt, NotImplementedError, match, kv_caches=state)


def with_ring(tt, *, first_at=None, reverse=False, ring=True):
    """A copy of ``tt`` whose ring's first region starts at ``first_at``,
    flagged ``reverse``; with ``ring`` False, without the ring."""
    import copy

    regions = [copy.copy(region) for region in tt.slot_regions] if ring else []
    for region in regions:
        region.reverse_indexed = reverse
    if first_at is not None:
        regions[0].base_addr = first_at
    out = copy.copy(tt)
    out.slot_regions = regions
    if not ring:
        out.num_slots = 0
    return out


# ---------------------------------------------------------------------------
# The pure helpers
# ---------------------------------------------------------------------------


class TestSlotHelpers:
    def test_a_slot_table_must_fit_its_pool_clear_of_the_pages(self, stack):
        check = stack.fabric.check_slot_table
        pages = [(0, 8, "k")]  # 4 blocks: [0, 32)
        check([(32, 16, "ring.k"), (64, 4, "ring.s")], 2, 72, "local", pages, 4)
        for entries, pool in (
            ([(24, 16, "ring.k")], 72),  # over the PAGE region
            ([(32, 16, "ring.k"), (60, 4, "ring.s")], 72),  # one over the other
            ([(48, 16, "ring.k")], 72),  # past the pool
            ([(-8, 4, "ring.k")], 72),
        ):
            with pytest.raises(ValueError):
                check(entries, 2, pool, "local", pages, 4)
        with pytest.raises(ValueError, match="0 slots"):
            check([(32, 16, "ring.k")], 0, 72, "local", pages, 4)

    def test_a_slot_moves_whole_slot_to_slot_in_destination_order(self, stack):
        offs = stack.fabric.slot_batch(
            [(100, 8), (0, 4)], [(40, 8), (500, 4)], 1, 2, 3, 3
        )
        assert tuple(column.tolist() for column in offs) == (
            [108, 4],
            [56, 508],
            [8, 4],
        )

    def test_slot_refusals(self, stack):
        batch = stack.fabric.slot_batch
        for args in (
            ([(0, 8)], [(0, 8)], 3, 0, 3, 3),  # source past its pool
            ([(0, 8)], [(0, 8)], 0, 3, 3, 3),  # destination past its pool
            ([(0, 8)], [(0, 8)], -1, 0, 3, 3),
            ([(0, 8)], [(0, 8)], 0, -1, 3, 3),
            ([(0, 8)], [(0, 4)], 0, 0, 3, 3),  # another slot size
            ([(0, 8)], [], 0, 0, 3, 3),
        ):
            with pytest.raises(ValueError):
                batch(*args)

    def test_batches_merge_in_destination_order(self, stack):
        pages = (np.array([0, 8]), np.array([16, 40]), np.array([8, 8]))
        slots = (np.array([64]), np.array([24]), np.array([16]))
        merged = stack.fabric.merged_batch(pages, slots)
        assert [column.tolist() for column in merged] == [
            [0, 64, 8],
            [16, 24, 40],
            [8, 16, 8],
        ]


# ---------------------------------------------------------------------------
# Handshake
# ---------------------------------------------------------------------------


class TestHandshake:
    def refused(self, stack, producer, meta, match):
        connect(stack, producer, meta)
        producer.posted = []
        with pytest.raises(ValueError, match=match):
            producer._write_pages(push_request(), engine(0), [1], [1])
        assert producer.posted == []

    def test_a_ring_of_another_geometry_is_refused(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        meta.slot_regions = [[o, u // 2, r] for o, u, r in meta.slot_regions]
        self.refused(stack, producer, meta, "first difference at region 0")

    def test_a_ring_of_other_regions_or_roles_is_refused(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        meta.slot_regions = meta.slot_regions[:-1]
        self.refused(stack, producer, meta, "19 slot regions to our 20")
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        meta.slot_regions[3][2] = "draft-ring:v.layer_3"
        self.refused(stack, producer, meta, "first difference at region 3")

    def test_a_ring_of_another_layout_is_refused(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        meta.slot_layout = "dspark-window-v1:w8192r65"
        self.refused(stack, producer, meta, "layout")

    def test_a_peer_ring_outside_its_pool_is_refused(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        meta.num_state_slots = SLOTS_D + 100
        self.refused(stack, producer, meta, "not inside")

    def test_a_ring_into_a_decode_without_one_is_refused(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        meta.slot_regions, meta.slot_layout, meta.num_state_slots = None, None, 0
        self.refused(stack, producer, meta, "keeps no per-request state slots")

    def test_a_last_stage_without_the_ring_into_a_decode_with_one_is_refused(
        self, stack, pd
    ):
        # The last stage holds the drafter: without its ring the decode's
        # would stay as an earlier request left it.
        p = pd.stages[1]
        bare = types.SimpleNamespace(
            tt=with_ring(p.tt, ring=False), pool_range=p.pool_range
        )
        producer, meta_p = window_connector(stack, bare, producer=True, stage=1)
        assert producer._slot_table == () and meta_p.slot_regions is None
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        self.refused(stack, producer, meta, "holds the drafter")

    def test_stage_0_without_the_ring_feeds_a_decode_with_one(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[0], producer=True, stage=0)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        connect(stack, producer, meta)
        posted = post(producer, push_request())
        assert len(posted) == 1


# ---------------------------------------------------------------------------
# The push
# ---------------------------------------------------------------------------


class TestPush:
    def test_stage_1_pushes_the_ring_in_the_batch_of_its_pages(self, stack, pd):
        p, d = pd.stages[1], pd.ranks[0]
        producer, _ = window_connector(stack, p, producer=True, stage=1)
        _, meta = window_connector(stack, d, producer=False)
        connect(stack, producer, meta)
        # One post: the same session and batch as the pages.
        [(session, l_offs, r_offs, sizes)] = post(producer, push_request())
        assert session[0] == "session" and r_offs == sorted(r_offs)
        segments = set(zip(l_offs, r_offs, sizes))
        ring = ring_segments(p, d)
        assert len(ring) == RING_REGIONS and ring <= segments
        # The rest is exactly the push of the pages alone.
        producer._slot_table = ()
        [(_, *pages)] = post(producer, push_request())
        assert segments - ring == set(zip(*pages))
        assert len(sizes) == len(pages[0]) + RING_REGIONS

    def test_stage_0_pushes_its_pages_as_it_did(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[0], producer=True, stage=0)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        connect(stack, producer, meta)
        with_slots = post(producer, push_request())
        without = post(producer, push_request(src_slot_index=-1, dst_slot_index=-1))
        assert with_slots == without
        # Nothing at or past the decode's ring.
        [(_, _, r_offs, sizes)] = with_slots
        assert max(r + n for r, n in zip(r_offs, sizes)) <= pd.ranks[0].ring_start

    @pytest.mark.parametrize("batch", [None, 7])
    def test_every_d_rank_gets_the_prefills_ring_byte_exact(self, stack, pd, batch):
        env = {} if batch is None else {"ATOM_MORIIO_PUSH_SEGMENT_BATCH": str(batch)}
        for rank, d in enumerate(pd.ranks):
            before = d.pool.clone()
            written = torch.zeros(d.pool.numel(), dtype=torch.uint8)
            try:
                _, meta = window_connector(stack, d, producer=False)
                with mock.patch.dict("os.environ", env):
                    for stage, p in enumerate(pd.stages):
                        producer, _ = window_connector(
                            stack, p, producer=True, stage=stage
                        )
                        connect(stack, producer, meta, rank)
                        posted = post(producer, push_request(), rank)
                        if batch is not None and stage == 1:
                            assert len(posted) > 1
                        land(posted, p.pool, d.pool, written)
                # The ring through the views the draft reads.
                p_ring = draft_ring_views(pd.stages[1].window, SRC_SLOT, stack)
                d_ring = draft_ring_views(d.window, DST_SLOT, stack)
                for p_view, d_view in zip(p_ring, d_ring, strict=True):
                    assert torch.equal(as_bytes(d_view), as_bytes(p_view))
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(
                        d.window.state_entry_views(DST_SLOT),
                        pd.stages[1].window.state_entry_views(SRC_SLOT),
                    )
                )
                # Each byte of the blocks and of the slot once, nothing else.
                expected = block_mask(d, DST) | slot_mask(d, DST_SLOT)
                assert torch.equal(written, expected.to(torch.uint8))
                assert torch.equal(d.pool[~expected], before[~expected])
            finally:
                d.pool.copy_(before)

    def test_an_incremental_push_skips_held_blocks_and_moves_the_ring(self, stack, pd):
        d = pd.ranks[1]
        before = d.pool.clone()
        written = torch.zeros(d.pool.numel(), dtype=torch.uint8)
        try:
            _, meta = window_connector(stack, d, producer=False)
            # The WRITE_REQ of a decode holding the first 3 blocks
            # (`_request_write`): both lists past them, the slots whole.
            request = push_request(
                dst_block_ids=DST[3:], src_block_ids=SRC[3:], skipped_blocks=3
            )
            for stage, p in enumerate(pd.stages):
                producer, _ = window_connector(stack, p, producer=True, stage=stage)
                connect(stack, producer, meta, 1)
                producer.posted = []
                [push] = producer._write_blocks(dict(request), engine(1))
                while push.remaining:
                    push.post_next()
                land(producer.posted, p.pool, d.pool, written)
            held = block_mask(d, DST[:3])
            expected = block_mask(d, DST[3:]) | slot_mask(d, DST_SLOT)
            assert torch.equal(written, expected.to(torch.uint8))
            assert torch.equal(d.pool[held], before[held])
            for a, b in zip(
                d.window.state_entry_views(DST_SLOT),
                pd.stages[1].window.state_entry_views(SRC_SLOT),
                strict=True,
            ):
                assert torch.equal(a, b)
        finally:
            d.pool.copy_(before)

    @pytest.mark.parametrize(
        "src, dst, match",
        [
            (SLOTS_P, 0, "source state slot 3"),
            (0, SLOTS_D, "destination state slot 2"),
            (-1, 0, "source state slot -1"),
            (0, -1, "destination state slot -1"),
        ],
    )
    def test_slots_out_of_range_are_refused_before_anything_is_posted(
        self, stack, pd, src, dst, match
    ):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        connect(stack, producer, meta)
        producer.posted = []
        request = push_request(src_slot_index=src, dst_slot_index=dst)
        with pytest.raises(ValueError, match=match):
            producer._write_pages(request, engine(0), [1], [1])
        assert producer.posted == []

    def test_a_decode_at_another_tp_is_refused(self, stack, pd):
        producer, _ = window_connector(stack, pd.stages[1], producer=True, stage=1)
        _, meta = window_connector(stack, pd.ranks[0], producer=False)
        connect(stack, producer, meta)
        producer.posted = []
        with pytest.raises(ValueError, match="between equal TP sizes"):
            producer._slot_segments(push_request(decode_tp_size=4), engine(0), 4)
        assert producer.posted == []


def test_the_push_waits_for_the_rings_context_write():
    """The ring moves in the batch of the pages, so it waits for the KV-ready
    event they wait for (`_source_ready`): the runner records it after joining
    the draft's context K/V write into the ring, on both of the forward's
    exits (a PP stage and a middle chunk leave early)."""
    source = (ROOT / "atom/model_engine/model_runner.py").read_text()
    body = source[source.index("    def forward(self, batch: ScheduledBatch)") :]
    body = body[: body.index("\n    def ", 10)]
    write = body.index("self._compute_draft_kv(")
    ready = "self._record_kv_cache_ready(batch)"
    exits = [i for i in range(len(body)) if body.startswith(ready, i)]
    assert len(exits) == 2
    for at in exits:
        assert write < body.rindex("self._join_draft_kv()", 0, at) < at


# ---------------------------------------------------------------------------
# The decode asks
# ---------------------------------------------------------------------------


class TestDecodeAsks:
    def asker(self, write_path, ring=True):
        conn = write_path.make(producer=False)
        conn.tp_size, conn.tp_rank = 1, 0
        conn.use_fabric = True
        conn.request_id_to_transfer_id = {"d": 9}
        if ring:
            conn._slot_table = ((4096, 64, "draft-ring:k.layer_0"),)
        return conn

    def meta(self, write_path, src, dst):
        meta = write_path.recv_meta(
            DST, SRC, remote_slot_index=src, local_slot_index=dst, remote_pp_size=2
        )
        meta.tp_size = 1
        return meta

    @pytest.mark.parametrize("src, dst", [(-1, 1), (2, -1), (-1, -1)])
    def test_a_ring_rank_asks_for_no_push_without_both_slots(
        self, write_path, src, dst
    ):
        conn = self.asker(write_path)
        conn._request_write("d", self.meta(write_path, src, dst))
        assert conn._failed_before_read == {"d"}
        assert not any(frames[0] == b"write_req" for frames, _, _ in conn.sent)

    def test_it_asks_both_stages_with_both_slots(self, write_path):
        conn = self.asker(write_path)
        conn._request_write("d", self.meta(write_path, 2, 1))
        asks = [msgpack.loads(f[1]) for f, _, _ in conn.sent]
        assert len(asks) == 2
        assert {(a["src_slot_index"], a["dst_slot_index"]) for a in asks} == {(2, 1)}
        assert not conn._failed_before_read

    def test_a_rank_without_state_asks_as_it_did(self, write_path):
        conn = self.asker(write_path, ring=False)
        conn._request_write("d", self.meta(write_path, -1, -1))
        assert len(conn.sent) == 2 and not conn._failed_before_read


# ---------------------------------------------------------------------------
# ATOM_MORIIO_TRANSFER_STATS and ATOM_MORIIO_VERIFY
# ---------------------------------------------------------------------------


class TestStatsAndVerify:
    def stats_line(self, stack, write_path, caplog, **extra):
        conn = write_path.make(producer=True)
        conn._transfer_stats = True
        request = write_path.push_request(**extra)
        request.update(_page_stats=(100.5, 10**9, 4, 780))
        clock = types.SimpleNamespace(monotonic=lambda: 101.0, time=lambda: 0.0)
        caplog.clear()
        with (
            mock.patch.object(stack.conn, "time", clock),
            caplog.at_level("INFO", logger="atom"),
        ):
            conn._finish_write(request, ok=True)
        [line] = [
            r.getMessage() for r in caplog.records if "transfer stats" in r.getMessage()
        ]
        return line

    def test_stats_name_the_slot_bytes_only_when_a_slot_moved(
        self, stack, write_path, caplog
    ):
        line = self.stats_line(stack, write_path, caplog, _slot_bytes=22302720)
        assert line.endswith("segments=780 tp=1 slot_bytes=22302720")
        line = self.stats_line(stack, write_path, caplog)
        assert line.endswith("segments=780 tp=1")

    def test_the_push_counts_the_ring_in_its_stats(self, stack, pd):
        p, d = pd.stages[1], pd.ranks[0]
        producer, _ = window_connector(stack, p, producer=True, stage=1)
        _, meta = window_connector(stack, d, producer=False)
        connect(stack, producer, meta)
        request = push_request()
        [(_, _, _, sizes)] = post(producer, request)
        _, nbytes, blocks, segments = request["_page_stats"]
        ring = sum(unit for _, unit, _ in ring_table(p))
        assert request["_slot_bytes"] == ring == 22302720
        assert (nbytes, blocks, segments) == (sum(sizes), len(DST), len(sizes))

    def test_verify_compares_the_ring_slot_with_the_producers(self, stack, pd, caplog):
        d = pd.ranks[0]
        original = d.pool.clone()
        try:
            consumer = self._landed(stack, pd)
            with caplog.at_level("INFO", logger="atom"):
                consumer._verify_state_landed("d")
            assert "all 20 state tensors match the producer" in caplog.text
        finally:
            d.pool.copy_(original)

    def test_verify_names_a_ring_byte_that_differs(self, stack, pd, caplog):
        d = pd.ranks[0]
        original = d.pool.clone()
        try:
            consumer = self._landed(stack, pd)
            d.window.state_entry_views(DST_SLOT)[7][11] ^= 1
            with caplog.at_level("INFO", logger="atom"):
                consumer._verify_state_landed("d")
            assert "1 of 20 state tensors differ" in caplog.text, caplog.text
            assert "draft-ring:v.layer_2" in caplog.text
        finally:
            d.pool.copy_(original)

    def _landed(self, stack, pd):
        """Both stages pushed D rank 0 under ATOM_MORIIO_VERIFY and reported,
        the ring's stage first; the consumer, its pool left as landed."""
        d = pd.ranks[0]
        consumer, meta = window_connector(stack, d, producer=False, verify=True)
        prepare_consumer(consumer)
        consumer._verify_kv = True
        consumer._verify_state_before = {}
        consumer._write_reports_expected["d"] = 2
        consumer._verify_state_before["d"] = (
            DST_SLOT,
            consumer._state_digest(DST_SLOT),
        )
        reports = []
        written = torch.zeros(d.pool.numel(), dtype=torch.uint8)
        for stage, p in enumerate(pd.stages):
            producer, _ = window_connector(
                stack, p, producer=True, stage=stage, verify=True
            )
            connect(stack, producer, meta)
            request = push_request()
            land(post(producer, request), p.pool, d.pool, written)
            assert ("state_digest" in request) is (stage == 1)
            reports.append((stage, request))
        # The ring's stage reports first: its digest is kept all the same.
        for stage, request in reversed(reports):
            consumer._record_write_report(
                "d",
                True,
                request.get("state_digest"),
                request["page_digest"],
                stage=stage,
            )
        assert consumer._write_reports == {"d": True}
        assert consumer._write_state_digests["d"] == reports[1][1]["state_digest"]
        return consumer


# ---------------------------------------------------------------------------
# The decode's scheduler: incremental push
# ---------------------------------------------------------------------------


def consumer_scheduler(stack, ring, bm):
    sched = object.__new__(stack.conn.MoRIIOConnectorScheduler)
    sched.__dict__.update(
        is_producer=False,
        hash_block_size=BLOCK,
        _reqs_need_recv={},
        request_id_to_transfer_id={},
        transfer_id_to_request_id={},
        _block_manager=bm,
        _push_skips_held=True,
        _state_moves_as_slots=ring,
    )
    return sched


def ring_seq():
    return types.SimpleNamespace(
        id=11,
        block_table=list(range(20, 28)),
        state_slot=3,
        num_cached_tokens=5 * BLOCK,
        has_per_req_cache=True,
        kv_transfer_params={"do_remote_prefill": True, "transfer_id": 11},
    )


def flags(stack, push, everything):
    envs = stack.conn.envs
    return (
        mock.patch.object(envs, "ATOM_MORIIO_INCREMENTAL_PUSH", push),
        mock.patch.object(envs, "ATOM_MORIIO_INCREMENTAL_PUSH_ALL", everything),
    )


@pytest.mark.parametrize("everything", [False, True])
@pytest.mark.parametrize("ring", [False, True])
def test_a_ring_request_skips_held_blocks_with_page_checkpoints(
    stack, ring, everything
):
    """The ring's PAGE checkpoint images stay on the decode and never ride a
    push, so its request skips as one without state; another state behind
    PAGE checkpoints keeps the full push."""
    bm = types.SimpleNamespace(paged_state_checkpoints=object())
    sched = consumer_scheduler(stack, ring, bm)
    seq = ring_seq()
    push, everything_patch = flags(stack, True, everything)
    with push, everything_patch:
        offset = sched.pd_receive_block_offset(seq, 8, 5)
        rewrites = sched.receive_rewrites_prefix(seq)
        sched.update_state_after_alloc(seq)
    held = seq.kv_transfer_params["num_computed_blocks"]
    assert (offset, held) == ((5, 5) if ring else (0, 0))
    # A pool other pools read gives a hit only under the switch, as before.
    assert rewrites is not (ring and everything)


def test_the_flag_off_still_pushes_everything(stack):
    sched = consumer_scheduler(stack, True, None)
    sched._push_skips_held = False
    seq = ring_seq()
    push, everything = flags(stack, False, True)
    with push, everything:
        assert sched.pd_receive_block_offset(seq, 8, 5) == 0
        sched.update_state_after_alloc(seq)
    assert seq.kv_transfer_params["num_computed_blocks"] == 0


def scheduler_config(window_state=True, protocol="fabric", spec=True):
    draft = types.SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"], sliding_window=4096
    )
    kv = kv_config("kv_consumer", protocol=protocol)
    return types.SimpleNamespace(
        kv_transfer_config=kv,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        kv_cache_block_size=BLOCK,
        decode_context_parallel_size=1,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=4, data_parallel_rank=1
        ),
        state_transfer_slots=0,
        speculative_config=(
            types.SimpleNamespace(draft_model_hf_config=draft, num_speculative_tokens=7)
            if spec
            else None
        ),
        dspark=types.SimpleNamespace(draft_window_state=window_state),
    )


@pytest.mark.parametrize(
    "config, push, expected",
    [
        (scheduler_config(), True, True),
        (scheduler_config(), False, False),  # no incremental push at all
        (scheduler_config(window_state=False), True, False),  # the draft's pages
        (scheduler_config(spec=False), True, False),
        (scheduler_config(protocol="rdma"), True, False),  # RDMA moves no ring
    ],
)
def test_the_decode_scheduler_knows_its_state_is_the_ring(
    stack, monkeypatch, config, push, expected
):
    monkeypatch.delenv("ATOM_MORIIO_MODE", raising=False)
    with (
        mock.patch.object(stack.conn.envs, "ATOM_MORIIO_INCREMENTAL_PUSH", push),
        mock.patch.object(stack.conn, "get_open_port", lambda: 1),
        mock.patch.object(stack.conn, "get_ip", lambda: "10.0.0.2"),
    ):
        sched = stack.conn.MoRIIOConnectorScheduler(config)
    assert sched._state_moves_as_slots is expected
