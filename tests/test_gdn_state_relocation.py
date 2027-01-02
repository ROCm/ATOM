# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for relocating a GDN state slot's bytes.
#
# GDN checkpoints by forking, so this path is not about checkpoints: moving the
# state pool's boundary has to be able to shift a slot out of the way, and that
# is a byte move whatever mechanism the class uses to checkpoint.
#
# The unit that moves is one slot -- one complete recurrent state, across every
# layer. A request under speculative decoding holds `1 + num_spec` of them, but
# they are allocated one at a time and need not be adjacent, so relocating such
# a request is several pairs rather than one wider pair. That is the whole point
# of the per-slot allocation: a checkpoint holds a committed state and has no
# speculation to roll back, so it costs one slot rather than a full group.

import math
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.spec_decode.draft_window import DraftWindow
from atom.spec_decode.dspark_window_ring import DSparkWindowRing

# Without AITER (the CPU runner) the attention backends' kernel imports are
# stand-ins; these tests reach no kernel.
with atom_without_aiter() as _load:
    MooncakeConnector = _load(
        "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"
    ).MooncakeConnector
    _types = _load("atom.kv_transfer.disaggregation.types")
    _gdn = _load("atom.model_ops.attentions.gdn_attn")
    K3 = _load("atom.model_ops.attentions.kimi_mla_gdn_attn")
INDEX_CACHE_ROLE = _types.INDEX_CACHE_ROLE
KVTransferRegion = _types.KVTransferRegion
KVTransferTensors = _types.KVTransferTensors
PageRegion = _types.PageRegion
GDNStateMixin = _gdn.GDNStateMixin
slot_indexed_caches = _gdn.slot_indexed_caches

LAYERS = 3
SLOTS = 12
# A conv unit is (conv_kernel - 1 + num_spec) rows of [q | k | v].
SHAPE_K = (2, 6)
SHAPE_V = (2, 3, 4)


CAP = 6
REC_K = (2, 5)
REC_V = (2, 3)


@pytest.fixture(autouse=True)
def _tp_size(monkeypatch):
    """The K3 builder reads its TP size from the TP group, which no test here
    initializes. One rank unless a test sets another."""
    tp = SimpleNamespace(world_size=1)
    monkeypatch.setattr(K3, "get_tp_group", lambda: tp)
    return tp


def build(num_spec: int, replayssm: bool = False):
    """Caches whose every (layer, slot) plane carries a distinct value."""
    k = torch.zeros((LAYERS, SLOTS) + SHAPE_K)
    v = torch.zeros((LAYERS, SLOTS) + SHAPE_V)
    for layer in range(LAYERS):
        for slot in range(SLOTS):
            k[layer, slot] = layer * 100 + slot
            v[layer, slot] = -(layer * 100 + slot)
    runner = SimpleNamespace(mamba_k_cache=k, mamba_v_cache=v)
    if replayssm:
        # Distinct per (layer, slot) here too, and a cursor that is distinct
        # per slot -- a relocation that drops either is then visible rather
        # than accidentally right.
        bufs = {}
        for name, shape in (
            ("replayssm_buf_k", (CAP,) + REC_K),
            ("replayssm_buf_u", (CAP,) + REC_V),
            ("replayssm_buf_g", (CAP,) + REC_K),
        ):
            t = torch.zeros((LAYERS, SLOTS) + shape)
            for layer in range(LAYERS):
                for slot in range(SLOTS):
                    t[layer, slot] = layer * 100 + slot + 0.5
            bufs[name] = t
        setattr_all(runner, bufs)
        runner.replayssm_write_pos = torch.arange(1, SLOTS + 1, dtype=torch.int32)
    stub = SimpleNamespace(
        num_spec=num_spec,
        replayssm=replayssm,
        model_runner=runner,
    )
    return stub, k, v


def setattr_all(obj, mapping):
    for name, value in mapping.items():
        setattr(obj, name, value)


@pytest.mark.parametrize("num_spec", [0, 2])
def test_relocation_moves_every_layer_of_the_slot(num_spec):
    """And moves exactly one slot, whatever `num_spec` says.

    Parametrized over `num_spec` precisely because the answer must not depend
    on it: the slot is the unit, so a wider request is more pairs, not a wider
    pair. Under the old group-width relocation this moved `1 + num_spec` slots
    and the two parametrizations disagreed.
    """
    stub, k, v = build(num_spec)
    before_k, before_v = k.clone(), v.clone()

    GDNStateMixin.relocate_state_slots(stub, [(1, 3)])

    assert torch.equal(k[:, 3], before_k[:, 1])
    assert torch.equal(v[:, 3], before_v[:, 1])
    # The source is untouched: relocation duplicates, the caller retires the
    # old index afterwards.
    assert torch.equal(k[:, 1], before_k[:, 1])


def test_relocation_leaves_every_other_slot_alone():
    stub, k, v = build(num_spec=2)
    before_k, before_v = k.clone(), v.clone()

    GDNStateMixin.relocate_state_slots(stub, [(1, 3)])

    for slot in range(SLOTS):
        if slot == 3:
            continue
        assert torch.equal(k[:, slot], before_k[:, slot])
        assert torch.equal(v[:, slot], before_v[:, slot])


def test_several_pairs_in_one_call():
    stub, k, _ = build(num_spec=1)
    before_k = k.clone()

    GDNStateMixin.relocate_state_slots(stub, [(0, 2), (1, 3)])

    for src, dst in ((0, 2), (1, 3)):
        assert torch.equal(k[:, dst], before_k[:, src])


def test_a_whole_request_is_relocated_one_slot_at_a_time():
    """A speculating request's slots are not a span and need not be adjacent.

    Written as its own case because the old contract was the opposite one, and
    getting it wrong is silent: a caller that still passes a base index and
    expects `1 + num_spec` slots to follow would move two slots it does not own
    and leave the request's real ones behind.
    """
    stub, k, _ = build(num_spec=2)
    before_k = k.clone()
    # Scattered on purpose -- this is what `pop_many` may return.
    request_slots = [7, 2, 9]
    targets = [1, 4, 6]

    GDNStateMixin.relocate_state_slots(stub, list(zip(request_slots, targets)))

    for src, dst in zip(request_slots, targets):
        assert torch.equal(k[:, dst], before_k[:, src])


def test_no_pairs_is_a_no_op():
    stub, k, v = build(num_spec=2)
    before_k, before_v = k.clone(), v.clone()

    GDNStateMixin.relocate_state_slots(stub, [])

    assert torch.equal(k, before_k)
    assert torch.equal(v, before_v)


def test_replayssm_records_and_cursor_travel_with_the_slot():
    """Under ReplaySSM the records ARE the state, not a cache in front of it.

    The checkpoint only describes the sequence up to its last flush; the
    records carry everything since. Relocate one without the other and the
    request resumes against the destination slot's previous tenant -- and
    because the cursor decides how many records get folded, a stale cursor
    corrupts the rebuild even when the records themselves moved.
    """
    stub, _, _ = build(num_spec=7, replayssm=True)
    runner = stub.model_runner
    names = (
        "replayssm_buf_k",
        "replayssm_buf_u",
        "replayssm_buf_g",
        "replayssm_write_pos",
    )
    before = {n: getattr(runner, n).clone() for n in names}

    GDNStateMixin.relocate_state_slots(stub, [(1, 3)])

    for name in names[:3]:
        moved = getattr(runner, name)
        assert torch.equal(moved[:, 3], before[name][:, 1]), f"{name} left behind"
        assert torch.equal(
            moved[:, 2], before[name][:, 2]
        ), f"{name} clobbered a neighbour"
    cursor = runner.replayssm_write_pos
    assert cursor[3] == before["replayssm_write_pos"][1], "cursor left behind"
    assert cursor[2] == before["replayssm_write_pos"][2], "cursor clobbered a neighbour"


def test_baseline_relocation_does_not_look_for_replay_buffers():
    """`replayssm` off means the runner has no record buffers at all; touching
    them would be an AttributeError, not a silent miss."""
    stub, k, _ = build(num_spec=2)
    assert not hasattr(stub.model_runner, "replayssm_buf_k")
    before_k = k.clone()

    GDNStateMixin.relocate_state_slots(stub, [(0, 2)])

    assert torch.equal(k[:, 2], before_k[:, 0])


@pytest.mark.parametrize("num_spec", [0, 3])
def test_kpool_tail_relocation_uses_raw_slot_indices(num_spec):
    """The hybrid override receives the same raw-slot pairs as its base."""
    base, _, _ = build(num_spec=num_spec)
    tail = torch.zeros((2, SLOTS, 2, 4, 3))
    for layer in range(tail.shape[0]):
        for slot in range(SLOTS):
            tail[layer, slot] = layer * 100 + slot
    before = tail.clone()
    base.model_runner.kpool_tail_cache = tail
    hybrid = object.__new__(K3._KimiMLAGDNCommon)
    hybrid.model_runner = base.model_runner
    hybrid.num_spec = num_spec
    hybrid.replayssm = False

    hybrid.relocate_state_slots([(1, 3)])

    assert torch.equal(tail[:, 3], before[:, 1])
    for slot in range(SLOTS):
        if slot != 3:
            assert torch.equal(tail[:, slot], before[:, slot])


# --- Transfer regions ------------------------------------------------------
# `state_slot_regions` names the same bytes for a third caller, which unlike
# the other two holds no tensor: a peer's NIC, writing from an address it
# computed itself. A region that resolved a slot to the wrong offset would not
# raise -- it would land on another slot's plane and be transferred happily --
# so the arithmetic is pinned here rather than left to the first deployment.


def test_a_region_resolves_a_slot_to_that_slot_s_own_bytes():
    """For every layer, not just layer 0.

    The slot sits on axis 1, so a layer's planes are one contiguous run and
    the layers are a stride apart. Getting that backwards still yields a
    plausible address inside the cache.
    """
    stub, k, v = build(num_spec=0)

    regions, num_slots = GDNStateMixin.state_slot_regions(stub)

    assert num_slots == SLOTS
    assert len(regions) == 2 * LAYERS
    for cache, own in ((k, regions[:LAYERS]), (v, regions[LAYERS:])):
        for layer, region in enumerate(own):
            for slot in range(SLOTS):
                assert region.unit_addr(slot) == cache[layer, slot].data_ptr()


def test_a_region_stops_at_the_end_of_its_own_layer():
    """`total_bytes` is what gets registered with the RDMA engine and what
    bounds the peer's addressing. A region running to the end of the cache
    would claim the following layers' bytes as its own slots.
    """
    stub, _, _ = build(num_spec=0)

    regions, _ = GDNStateMixin.state_slot_regions(stub)

    for region in regions:
        assert region.total_bytes == SLOTS * region.unit_bytes
        last_slot_end = region.unit_addr(SLOTS - 1) + region.unit_bytes
        assert last_slot_end == region.base_addr + region.total_bytes


@pytest.mark.parametrize("replayssm", [False, True])
def test_the_regions_describe_every_byte_the_relocation_moves(replayssm):
    """The drift guard between the two.

    Both read `_slot_indexed_caches`, so a cache added to one is added to the
    other; this pins that the region builder also describes each of them
    *whole*, which the shared list alone does not say.
    """
    stub, _, _ = build(num_spec=0, replayssm=replayssm)

    regions, _ = GDNStateMixin.state_slot_regions(stub)

    described = sum(r.total_bytes for r in regions)
    expected = sum(
        c.numel() * c.element_size()
        for c in slot_indexed_caches(stub.model_runner, replayssm)
    )
    if replayssm:
        pos = stub.model_runner.replayssm_write_pos
        expected += pos.numel() * pos.element_size()
    assert described == expected


def test_the_write_cursor_gets_a_region_of_its_own():
    """It has no layer axis -- one int32 per slot -- so it is one region with
    an element-sized unit, not one per layer like everything else. Omitting it
    would send records the peer cannot tell the extent of.
    """
    plain, _, _ = build(num_spec=0)
    replay, _, _ = build(num_spec=0, replayssm=True)

    plain_regions, _ = GDNStateMixin.state_slot_regions(plain)
    replay_regions, _ = GDNStateMixin.state_slot_regions(replay)

    # Three more (layer, slot) buffers, plus the cursor.
    assert len(replay_regions) == len(plain_regions) + 3 * LAYERS + 1

    cursor = replay_regions[-1]
    write_pos = replay.model_runner.replayssm_write_pos
    assert cursor.unit_bytes == write_pos.element_size()
    for slot in range(SLOTS):
        assert cursor.unit_addr(slot) == write_pos[slot].data_ptr()


# --- Joining the two halves (K3) -------------------------------------------
# K3's cache is half paged and half slot-indexed, and the MLA base class
# describes only the paged half. Everything above pins the slot half in
# isolation; these pin that it reaches the connector attached to the other
# one, and only when a peer is actually going to read it.


class _MLABase:
    """Stands in for `AiterMLAMetadataBuilder`: block regions, no slot half."""

    BLOCKS = 7

    def get_kv_transfer_tensors(self):
        tensors = KVTransferTensors(
            pages=[PageRegion(KVTransferRegion(0x1000, 64 * self.BLOCKS, 64))],
            slot_regions=[],
        )
        tensors.set_block_count(self.BLOCKS)
        return tensors


class _Layer:
    """A bound module, as far as row placement reads one: its layer number."""

    def __init__(self, layer_num):
        self.layer_num = layer_num


# Eight layers, full attention at 3 and 7: the MLA rows are layers [3, 7] and
# the KDA slots layers [0, 1, 2, 4, 5, 6]. The second of two PP stages holds
# layers 4-7, so one MLA row (global MLA 1) and three KDA rows (global KDA 3-5),
# which is what the relocation fixture's three cache layers are.
NUM_HIDDEN_LAYERS = 8
FULL_ATTENTION_LAYERS = [3, 7]
SECOND_STAGE_ROWS = {
    K3.MLA_ROWS: {_Layer(7): 0},
    K3.LINEAR_STATE_ROWS: {_Layer(4): 0, _Layer(5): 1, _Layer(6): 2},
}


def kimi_builder(kv_transfer_config, pp_size=1, replayssm=False):
    """A K3 builder over the relocation fixture's caches.

    Concrete rather than a `SimpleNamespace` because the method under test
    calls `super()`, which needs a real MRO to walk -- the MLA half of the
    answer is the base class's to give.
    """

    class _Builder(K3._KimiMLAGDNCommon, _MLABase):
        def __init__(self):  # the real one wants a live ModelRunner
            pass

    stub, _, _ = build(num_spec=0, replayssm=replayssm)
    builder = _Builder()
    builder.model_runner = stub.model_runner
    builder.replayssm = replayssm
    builder.num_spec = 0
    builder._pool_rows = SECOND_STAGE_ROWS if pp_size > 1 else None
    builder.model_runner.config = SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        pipeline_parallel_size=pp_size,
        hf_config=SimpleNamespace(
            model_type="kimi_linear",
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            linear_conv_kernel_dim=SHAPE_K[0] + 1,
            # q, k and v convs of 2 channels each: SHAPE_K's 6 at TP1
            linear_num_key_heads=2,
            linear_key_head_dim=1,
        ),
    )
    builder.model_runner.full_attention_layers = FULL_ATTENTION_LAYERS
    builder.model_runner.has_mla_indexer = False
    # No checkpoint spec, so the answer is the P/D join alone rather than the
    # `lmcache_mp` checkpoint contract layered on it.
    builder.model_runner.state_runtime = SimpleNamespace(checkpoint_spec=None)
    builder.model_runner.num_spec_tokens = 0
    return builder


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        pytest.param(None, id="none"),
        pytest.param({}, id="empty"),
        pytest.param({"kv_connector": "lmcache_offload"}, id="offload"),
    ],
)
def test_an_aggregated_engine_is_left_exactly_as_the_base_class_answered(
    kv_transfer_config,
):
    """No peer, no slot regions -- including for the offload tier.

    The aggregated LMCache configuration is a populated `kv_transfer_config`
    that nobody transfers from, and it reads the state pool through
    `state_backend` rather than through regions. Describing the pool twice
    would be harmless; treating this as disaggregated and rejecting it would
    take down a configuration that works today, which is why `lmcache_offload`
    is a case here rather than folded into the truthiness of the dict.
    """
    builder = kimi_builder(kv_transfer_config)

    tensors = builder.get_kv_transfer_tensors()

    assert tensors.slot_regions == []
    assert tensors.num_slots == 0
    assert tensors.num_blocks == _MLABase.BLOCKS


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        pytest.param({"kv_connector": "mooncake"}, id="mooncake"),
        pytest.param(
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_offload"},
                    {"kv_connector": "mooncake"},
                ],
            },
            id="multi",
        ),
        # MoRIIO moves the state from the `per_request_state` tensors it
        # registers; the regions it is handed are the same pools.
        pytest.param({"kv_connector": "moriio"}, id="moriio"),
    ],
)
def test_a_pd_peer_gets_both_halves(kv_transfer_config):
    """Including behind `multi`, which is how a prefill node that also offloads
    is configured -- the slot half must not depend on the P/D backend being
    named at the top level.
    """
    builder = kimi_builder(kv_transfer_config)

    tensors = builder.get_kv_transfer_tensors()

    assert tensors.num_slots == SLOTS
    assert len(tensors.slot_regions) == 2 * LAYERS
    # The paged half survives the join.
    assert len(tensors.block_regions) == 1
    assert tensors.num_blocks == _MLABase.BLOCKS


def test_a_pd_connector_that_cannot_move_the_state_is_refused(monkeypatch):
    """A P/D backend that moves block regions only would move the
    full-attention layers, report success and leave decode running the
    linear-attention ones on a zeroed state.
    """
    from atom.kv_transfer.disaggregation import factory

    monkeypatch.setattr(factory, "resolve_pd_backend", lambda config: "nixl")
    builder = kimi_builder({"kv_connector": "nixl"})

    with pytest.raises(NotImplementedError, match="mooncake or moriio"):
        builder.get_kv_transfer_tensors()


def test_moriio_keeps_refusing_pp():
    """Only the Mooncake path places a PP stage's rows by layer; MoRIIO reads
    none of that placement."""
    builder = kimi_builder({"kv_connector": "moriio"}, pp_size=2)

    with pytest.raises(NotImplementedError, match="over moriio does not support"):
        builder.get_kv_transfer_tensors()


def test_a_pp_stage_keeps_the_base_placement_of_its_index_regions():
    """The base builder already placed this stage's index region after every
    MLA row (peer region 4); its MLA placement (9) does not follow Kimi's
    layer numbering, so only the tail past the MLA rows is kept."""
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2)

    block, slots = builder._pp_consumer_region_indices([9, 4], 2, 1, 6)

    assert block == [1, 4]
    assert slots == [3, 4, 5, 9, 10, 11]


def test_an_unpooled_sparse_pp_stage_is_placed_end_to_end(monkeypatch):
    """K3.1's path through `get_kv_transfer_tensors`: an index-holding PP stage
    is not refused, and its index region keeps the base's placement."""

    def mla_and_index(self):
        tensors = KVTransferTensors(
            pages=[
                PageRegion(KVTransferRegion(0x1000, 64 * self.BLOCKS, 64)),
                PageRegion(
                    KVTransferRegion(
                        0x9000, 16 * self.BLOCKS, 16, semantic_role=INDEX_CACHE_ROLE
                    )
                ),
            ],
            slot_regions=[],
        )
        tensors.set_block_count(self.BLOCKS)
        # The base's own MLA placement (9) is replaced; its index region (4) is kept.
        tensors.block_region_consumer_indices = [9, 4]
        return tensors

    monkeypatch.setattr(_MLABase, "get_kv_transfer_tensors", mla_and_index)
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2)
    builder.model_runner.has_mla_indexer = True  # index_kpool unset: 1

    tensors = builder.get_kv_transfer_tensors()

    assert tensors.block_region_consumer_indices == [1, 4]
    assert tensors.slot_region_consumer_indices == [3, 4, 5, 9, 10, 11]


@pytest.mark.parametrize(
    ("base", "num_block", "num_index"),
    [([9, 8, 4], 3, 1), ([4, 5], 2, 2)],
    ids=["one_mla_row_short", "one_mla_row_over"],
)
def test_a_sparse_pp_stage_refuses_an_mla_count_it_did_not_place(
    base, num_block, num_index
):
    """The stage places one MLA row. A splice at the wrong point would keep the
    base's placement for an MLA row, or drop an index row, at the same length."""
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2)

    with pytest.raises(RuntimeError, match="MLA PAGE regions published"):
        builder._pp_consumer_region_indices(base, num_block, num_index, 6)


def test_a_pooled_indexer_keeps_refusing_pp(monkeypatch):
    """GLM-5.3-Flash pools index keys; its tail cache is no slot region, so a
    PP prefill would report a transfer that left those keys behind."""
    monkeypatch.setenv("ATOM_GLM5_KPOOL", "1")
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2)
    builder.model_runner.has_mla_indexer = True
    builder.model_runner.config.hf_config.index_kpool = 4

    with pytest.raises(NotImplementedError, match="pooled sparse indexer"):
        builder.get_kv_transfer_tensors()


@pytest.mark.parametrize(
    "builder_cls", ("KimiAiterMLAGDNMetadataBuilder", "KimiTritonMLAGDNMetadataBuilder")
)
@pytest.mark.parametrize(("kpool", "staged"), [(1, True), (4, False)])
def test_both_kimi_builders_stage_dcp_index_pages_only_unpooled(
    monkeypatch, builder_cls, kpool, staged
):
    """The DCP gather splits per-token index pages; a pooled key covers
    `index_kpool` tokens, so neither MLA backend stages a pooled index."""
    monkeypatch.setenv("ATOM_GLM5_KPOOL", "1")
    builder = object.__new__(getattr(K3, builder_cls))
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace(index_kpool=kpool))
    )

    assert builder._supports_dcp_index_staging() is staged


def test_a_pp_stage_places_its_rows_by_layer_number():
    """From this stage's `start_layer` of 4, the connector's fallback would put
    its one MLA row at peer region 4 and its KDA state at 4-6, past the peer's
    two MLA rows and onto other layers' state. Placed by layer number, the MLA
    row is the peer's second and the KDA rows its fourth to sixth, conv then
    SSM.
    """
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2)

    tensors = builder.get_kv_transfer_tensors()

    assert tensors.block_region_consumer_indices == [1]
    assert tensors.slot_region_consumer_indices == [3, 4, 5, 9, 10, 11]


def test_the_last_stage_places_the_drafters_mla_row_after_the_targets():
    """The drafter's layer 8 is past the target's eight, so it has no target
    MLA position; the peer lists draft rows after the target's two."""
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2)
    builder._pool_rows = {
        **SECOND_STAGE_ROWS,
        K3.MLA_ROWS: {_Layer(7): 0, _Layer(NUM_HIDDEN_LAYERS): 1},
    }

    mla, slots = builder._pp_consumer_region_indices(None, 2, 0, 6)

    assert mla == [1, 2]
    assert slots == [3, 4, 5, 9, 10, 11]


def test_a_pp_stage_places_replayssm_records_and_the_cursor():
    """Three more per-layer groups, then the one cursor every layer shares."""
    builder = kimi_builder({"kv_connector": "mooncake"}, pp_size=2, replayssm=True)

    tensors = builder.get_kv_transfer_tensors()

    kda = [3, 4, 5]
    assert tensors.slot_region_consumer_indices == [
        group * 6 + pos for group in range(5) for pos in kda
    ] + [30]


def test_a_single_stage_leaves_region_placement_to_the_connector():
    tensors = kimi_builder({"kv_connector": "mooncake"}).get_kv_transfer_tensors()

    assert tensors.block_region_consumer_indices is None
    assert tensors.slot_region_consumer_indices is None


def test_kda_slot_regions_publish_their_tp_shards():
    """A conv unit is rows of [q | k | v], each run sharded by head blocks; an
    SSM unit and a ReplaySSM record are sharded along their leading head axis.
    The cursor is the same on every rank, so it is marked replicated instead.
    """
    builder = kimi_builder({"kv_connector": "mooncake"}, replayssm=True)

    tensors = builder.get_kv_transfer_tensors()

    rows, channels = SHAPE_K
    f32 = 4  # the fixture's caches are float32
    records = [(CAP,) + shape for shape in (REC_K, REC_V, REC_K)]
    assert tensors.slot_region_tp_segments == (
        [(channels // 3 * f32,) * (3 * rows)] * LAYERS
        + [(math.prod(SHAPE_V) * f32,)] * LAYERS
        + [(math.prod(shape) * f32,) for shape in records for _ in range(LAYERS)]
        + [None]
    )
    assert tensors.slot_region_tp_replicated == [False] * (5 * LAYERS) + [True]
    for region, segments in zip(tensors.slot_regions, tensors.slot_region_tp_segments):
        if segments is not None:
            assert sum(segments) == region.unit_bytes


# --- The released DSpark draft's window ring, in the same slot (K3.1) -------

RING = DSparkWindowRing(
    layers=2,
    kv_heads=2,
    head_dim=3,
    draft_window=DraftWindow(window=10, read_page=4, lookahead=6, block_size=4),
    kv_dtype=torch.float32,
)


def ring_builder(monkeypatch, kv_transfer_config, pp_size=1, drafter=True):
    """`kimi_builder` constructed for that draft; under PP the last stage alone
    has the drafter."""
    monkeypatch.setattr(K3, "dspark_window_ring", lambda config: RING)
    monkeypatch.setattr(GDNStateMixin, "__init__", lambda self, model_runner: None)
    builder = kimi_builder(kv_transfer_config, pp_size, replayssm=True)
    runner = builder.model_runner
    runner.config.prefill_context_parallel_size = 1
    if drafter:
        runner.drafter = SimpleNamespace(model=None)
    K3._KimiMLAGDNCommon.__init__(builder, runner)
    return builder


def test_the_draft_ring_follows_the_state_in_the_slot_regions(monkeypatch):
    """Each K and V plane, then the tags, after the cursor here and in the peer's
    list. A K or V unit is sharded by head in every position; the tags are not."""
    builder = ring_builder(monkeypatch, {"kv_connector": "mooncake"}, pp_size=2)
    runner = builder.model_runner
    setattr_all(runner, builder.ring_planner.allocate(SLOTS, "cpu"))

    tensors = builder.get_kv_transfer_tensors()

    planes = (*runner.dspark_ring_kv, *runner.dspark_ring_tag)
    for region, plane in zip(tensors.slot_regions[-5:], planes, strict=True):
        assert region.total_bytes == plane.nbytes
        for slot in range(SLOTS):
            assert region.unit_addr(slot) == plane[slot].data_ptr()
    assert tensors.slot_region_consumer_indices[-6:] == [30, 31, 32, 33, 34, 35]
    heads = (RING.kv_heads * RING.head_dim * 4,) * RING.ring_tokens
    assert tensors.slot_region_tp_segments[-5:] == [heads] * 4 + [None]
    assert tensors.slot_region_tp_replicated[-6:] == [True] + [False] * 4 + [True]


def test_only_a_mooncake_prefill_keeps_the_draft_ring_under_pp(monkeypatch):
    """On its last stage; an earlier one counts no MLA row of the draft's, which
    would shift its index regions. Every stage refuses what cannot move the ring."""
    mooncake, moriio = {"kv_connector": "mooncake"}, {"kv_connector": "moriio"}
    decode = ring_builder(monkeypatch, {**mooncake, "kv_role": "kv_consumer"})
    first = ring_builder(monkeypatch, mooncake, pp_size=2, drafter=False)
    assert (decode.window_ring, first.window_ring) == (RING, None)
    assert first._global_num_draft_layers() == 0
    for transfer, why in ((None, "PP 2"), (moriio, "PP 2, P/D over moriio")):
        with pytest.raises(ValueError, match=f"this deployment has {why}$"):
            ring_builder(monkeypatch, transfer, pp_size=2, drafter=False)


def test_a_slot_region_that_no_prefill_stage_fills_fails_the_transfer():
    """The decode keeps a draft ring, the prefill does not: the decode would draft
    from the window its slot's last request left. The last stage knows."""
    args = transfer_args(0, 0)
    args["request_data"].update(
        consumer_slot_base_addrs=[0x2000, 0x3000], consumer_slot_bps=[64, 64]
    )
    stage = transfer_stub([(0x1000, 64)])
    stage.pp_size = 2
    assert MooncakeConnector._execute_block_slot_transfer(stage, **args)
    stage.pp_rank = 1
    with pytest.raises(RuntimeError, match="slot regions from 1 on"):
        MooncakeConnector._execute_block_slot_transfer(stage, **args)
    # A prefill that keeps no state at all; a last stage may have none of its own.
    stateless = transfer_stub([])
    with pytest.raises(RuntimeError, match="slot regions from 0 on"):
        MooncakeConnector._execute_block_slot_transfer(stateless, **args)
    stateless.pp_rank, stateless.pp_size = 1, 2
    assert MooncakeConnector._execute_block_slot_transfer(stateless, **args)
    with_ring = transfer_stub([(0x1000, 64), (0x4000, 64)])
    assert MooncakeConnector._execute_block_slot_transfer(with_ring, **args)


# ---- the producer's guard on a transfer that carries no slot ----------------
# Registering the regions is only half of it: the transfer also has to be
# handed a slot index. These two cases pin the boundary between "nothing
# slot-indexed to move", which is a legitimate skip, and "state to move and
# nowhere to move it from", which on K3 is 69 of 93 layers silently reading a
# zeroed state.


def transfer_stub(slot_regions):
    """The narrowest stand-in that reaches the Phase 2 guard.

    No block regions, so Phase 1 builds an empty descriptor list and the RDMA
    stub is handed nothing; that keeps the case about the slot bookkeeping.
    """
    return SimpleNamespace(
        _block_regions=[],
        _swa_block_regions=[],
        _slot_regions=slot_regions,
        # Identity, ignoring the consumer-side counts the real one cross-checks:
        # every phase asks for a map here and none of them is what these cases
        # are about.
        _consumer_region_map=lambda n, *_: list(range(n)),
        _block_region_consumer_indices=None,
        _slot_region_consumer_indices=None,
        _slot_region_tp_segments=None,
        _slot_region_tp_replicated=None,
        # No block regions: an empty plan.
        _block_plan=lambda *_: SimpleNamespace(cmap=[], cuts=None),
        _MAX_RDMA_ENTRIES_PER_BATCH=4096,
        # Matches the absence of the FP4 keys in `transfer_args`; the dtype
        # cross-check now runs before Phase 2 and would reject the pair first.
        _fp4_index_layout=False,
        _rdma_write=lambda *a, **k: True,
        _gather_slot=None,
        _staging_base_addr=0,
        _staging_slot_bytes=0,
        pp_rank=0,
        pp_size=1,
    )


def transfer_args(src_slot, dst_slot):
    return {
        "request_data": {
            "consumer_block_base_addrs": [],
            "consumer_block_bpb": [],
            "consumer_slot_base_addrs": [0x2000],
            "consumer_slot_bps": [64],
            "dst_slot_index": dst_slot,
        },
        "target": "peer",
        "src_block_ids": [],
        "dst_block_ids": [],
        "prefill_data": {"slot_index": src_slot},
        "req_id": "r0",
    }


@pytest.mark.parametrize(
    "src_slot, dst_slot",
    [(-1, 0), (0, -1), (-1, -1)],
)
def test_registered_slot_regions_with_no_slot_is_an_error(src_slot, dst_slot):
    """Either end missing is enough: the transfer has state to move and no
    slot to move it from or to. Skipping it returns success and leaves decode
    on a zeroed recurrent state, which reads as fluent output.
    """
    connector = transfer_stub([(0x1000, 64)])

    with pytest.raises(RuntimeError, match="zeroed recurrent state"):
        MooncakeConnector._execute_block_slot_transfer(
            connector, **transfer_args(src_slot, dst_slot)
        )


def test_no_slot_regions_still_skips():
    """The skip is right for a backend with nothing slot-indexed registered --
    turning it into an error would break every such transfer.
    """
    connector = transfer_stub([])
    args = transfer_args(-1, -1)
    args["request_data"].update(consumer_slot_base_addrs=[], consumer_slot_bps=[])

    assert MooncakeConnector._execute_block_slot_transfer(connector, **args) is True
