# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The released Kimi-K3.1 DSpark drafter behind P/D: its window ring travels with
the KDA state slot. A two-stage prefill and its decode are built over host
tensors and the producer's real slot transfer runs between them, its RDMA write
replaced by a memory copy, so what is checked is the bytes the decode would
draft from."""

import ctypes
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as _load:
    mc = _load("atom.kv_transfer.disaggregation.mooncake.mooncake_connector")
    types_ = _load("atom.kv_transfer.disaggregation.types")
    chunked = _load("atom.kv_transfer.disaggregation.chunked_prefill")
    K3 = _load("atom.model_ops.attentions.kimi_mla_gdn_attn")
    ring_mod = _load("atom.spec_decode.dspark_window_ring")
    window_mod = _load("atom.spec_decode.draft_window")

# Six KDA layers over two prefill stages; the drafter is on the second.
KDA_LAYERS = [0, 1, 2, 4, 5, 6]
STAGE_KDA = ([0, 1, 2], [4, 5, 6])
HEADS, HEAD_DIM, KV_HEADS, K, CONV = 4, 2, 4, 3, 4
CACHE_LEN = 2 * (K + 1)


@pytest.fixture
def tp(monkeypatch):
    group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(K3, "get_tp_group", lambda: group)
    return group


class _MLA:
    """The paged half of the builder: none, which is all this file is not about."""

    def get_kv_transfer_tensors(self):
        tensors = types_.KVTransferTensors(pages=[], slot_regions=[])
        tensors.set_block_count(1)
        return tensors


class Builder(K3._KimiMLAGDNCommon, _MLA):
    def __init__(self):  # the real one wants a live ModelRunner
        pass


class _Layer:
    def __init__(self, layer_num):
        self.layer_num = layer_num


def make_ring(kv_heads):
    return ring_mod.DSparkWindowRing(
        layers=2,
        kv_heads=kv_heads,
        head_dim=3,
        draft_window=window_mod.DraftWindow(
            window=10, read_page=4, lookahead=2 * K, block_size=4
        ),
        kv_dtype=torch.float32,
    )


def side(tp, *, layers, slots, tp_size=1, pp_size=1, ring=True, seed=0):
    """One rank's builder over its own caches, filled with `seed`'s noise."""
    gen = torch.Generator().manual_seed(seed)
    n, h = len(layers), HEADS // tp_size
    rand = lambda *shape: torch.randn(*shape, generator=gen)
    runner = SimpleNamespace(
        mamba_k_cache=rand(n, slots, CONV - 1 + K, 3 * h * HEAD_DIM),
        mamba_v_cache=rand(n, slots, h, HEAD_DIM, HEAD_DIM),
        replayssm_buf_k=rand(n, slots, h, CACHE_LEN, HEAD_DIM),
        replayssm_buf_u=rand(n, slots, h, CACHE_LEN, HEAD_DIM),
        replayssm_buf_g=rand(n, slots, h, CACHE_LEN, HEAD_DIM),
        replayssm_write_pos=torch.randint(0, 9, (slots,), dtype=torch.int32),
        num_spec_tokens=K,
        has_mla_indexer=False,
        full_attention_layers=[3, 7],
        state_runtime=SimpleNamespace(checkpoint_spec=None),
        config=SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "mooncake",
                "kv_role": "kv_producer" if pp_size > 1 else "kv_consumer",
            },
            pipeline_parallel_size=pp_size,
            hf_config=SimpleNamespace(
                model_type="kimi_linear",
                num_hidden_layers=8,
                linear_conv_kernel_dim=CONV,
                linear_num_key_heads=HEADS,
                linear_key_head_dim=HEAD_DIM,
            ),
        ),
    )
    b = Builder()
    b.model_runner, b.replayssm, b.num_spec = runner, True, K
    b._pool_rows = {
        K3.MLA_ROWS: {},
        K3.LINEAR_STATE_ROWS: {_Layer(layer): i for i, layer in enumerate(layers)},
    }
    if ring:
        b.window_ring = make_ring(KV_HEADS // tp_size)
        b.ring_planner = ring_mod.WindowRingPlanner(b.window_ring)
        for name, t in b.ring_planner.allocate(slots, "cpu").items():
            setattr(runner, name, t)
        runner.dspark_ring_kv.copy_(rand(*runner.dspark_ring_kv.shape))
        runner.dspark_ring_tag.random_(0, 10_000, generator=gen)
    tp.world_size = tp_size
    b.tensors = b.get_kv_transfer_tensors()
    return b


def connector(tensors, *, pp_rank=0, pp_size=1, tp_rank=0, tp_size=1):
    c = object.__new__(mc.MooncakeConnector)
    c.pp_rank, c.pp_size, c.tp_rank, c.tp_size, c.dcp_size = (
        pp_rank,
        pp_size,
        tp_rank,
        tp_size,
        1,
    )
    c._num_local_layers = c._start_layer = 0
    c._block_regions, c._per_block_bytes_list, c._block_region_roles = [], [], []
    c._block_region_consumer_indices, c._block_unit_specs = None, None
    c._block_head_major_runs = ()
    c._swa_block_regions, c._fp4_index_layout, c._gather_slot = [], False, None
    c._slot_regions = [(r.base_addr, r.unit_bytes) for r in tensors.slot_regions]
    c._slot_region_consumer_indices = tensors.slot_region_consumer_indices
    c._slot_region_tp_segments = tensors.slot_region_tp_segments
    c._slot_region_tp_replicated = tensors.slot_region_tp_replicated
    c._has_draft_ring = any(
        r.semantic_role == types_.DRAFT_RING_ROLE for r in tensors.slot_regions
    )
    c.writes = []

    def rdma(target, srcs, dsts, sizes, *a, **k):
        for s, d, n in zip(srcs, dsts, sizes, strict=True):
            ctypes.memmove(d, s, n)
        c.writes.append(len(srcs))
        return True

    c._rdma_write = rdma
    return c


def slot_request(decode, dst_slot, tp_rank=0, tp_size=1):
    """The part of a decode's write request the slot transfer reads."""
    regions = decode.tensors.slot_regions
    request = {
        "consumer_block_base_addrs": [],
        "consumer_block_bpb": [],
        "consumer_slot_base_addrs": [r.base_addr for r in regions],
        "consumer_slot_bps": [r.unit_bytes for r in regions],
        "dst_slot_index": dst_slot,
        "consumer_tp_size": tp_size,
        "consumer_tp_rank": tp_rank,
    }
    if any(r.semantic_role == types_.DRAFT_RING_ROLE for r in regions):
        request["consumer_draft_ring"] = True  # as `start_load_kv` puts it
    return request


def send(producer, decode, src_slot, dst_slot, tp_rank=0, tp_size=1):
    request = slot_request(decode, dst_slot, tp_rank, tp_size)
    return producer._execute_block_slot_transfer(
        request, "peer", [], [], {"slot_index": src_slot}, "r0"
    )


KDA = (
    "mamba_k_cache",
    "mamba_v_cache",
    "replayssm_buf_k",
    "replayssm_buf_u",
    "replayssm_buf_g",
)


@pytest.fixture
def prefill(tp):
    stages = [
        side(tp, layers=layers, slots=5, pp_size=2, ring=i == 1, seed=i)
        for i, layers in enumerate(STAGE_KDA)
    ]
    # The head's cursor is every stage's: they run the same steps.
    stages[1].model_runner.replayssm_write_pos.copy_(
        stages[0].model_runner.replayssm_write_pos
    )
    return stages


def test_the_decodes_slot_is_the_prefills_state_and_window(tp, prefill):
    decode = side(tp, layers=KDA_LAYERS, slots=7, seed=9)
    before = {
        name: getattr(decode.model_runner, name).clone()
        for name in (*KDA, "dspark_ring_kv", "dspark_ring_tag", "replayssm_write_pos")
    }
    for rank, stage in enumerate(prefill):
        assert send(connector(stage.tensors, pp_rank=rank, pp_size=2), decode, 3, 6)
    d, last = decode.model_runner, prefill[1].model_runner
    for name in KDA:
        for row, layer in enumerate(KDA_LAYERS):
            stage, local = divmod(row, 3)
            assert layer == STAGE_KDA[stage][local]
            src = getattr(prefill[stage].model_runner, name)
            assert torch.equal(getattr(d, name)[row, 6], src[local, 3]), (name, layer)
    assert torch.equal(d.dspark_ring_kv[:, 6], last.dspark_ring_kv[:, 3])
    assert torch.equal(d.dspark_ring_tag[:, 6], last.dspark_ring_tag[:, 3])
    assert d.replayssm_write_pos[6] == last.replayssm_write_pos[3]
    # No other slot of the decode is touched.
    for name, was in before.items():
        axis = 0 if name == "replayssm_write_pos" else 1
        keep = torch.tensor([i for i in range(7) if i != 6])
        assert torch.equal(
            getattr(d, name).index_select(axis, keep), was.index_select(axis, keep)
        ), name


def test_a_chunked_send_ends_with_the_state_and_the_window(tp, prefill):
    """Early handoff, which the router asks for when the decode has no DCP: the
    pages go while the prompt is computed, the slot once, after its last
    forward and with the slot it ended in."""
    decode = side(tp, layers=KDA_LAYERS, slots=7, seed=9)
    log = []
    for rank, stage in enumerate(prefill):
        c = connector(stage.tensors, pp_rank=rank, pp_size=2)
        c._send_transfer = SimpleNamespace(posted=True)
        c._rail_pool = c.transfer_engine = None
        c._notify_transfer_result = lambda data, success: log.append(success)
        slot_transfer = c._execute_block_slot_transfer

        def spy(*args, transfer=slot_transfer, **kw):
            log.append("pages" if kw.get("blocks_only") else "slot")
            return transfer(*args, **kw)

        c._execute_block_slot_transfer = spy
        state = chunked.ChunkedPrefill("r0", [4, 5], 8, block_size=4, slot_index=1)
        assert state.acquire(("decode", 0), 1)
        event = SimpleNamespace(synchronize=lambda: log.append("event"))
        state.publish(8, event)
        state.finish({"first_token": 1}, slot_index=3)  # moved by a checkpoint
        request = slot_request(decode, dst_slot=6)
        request |= {"request_id": "r0", "dst_block_ids": [0, 1]}
        request |= {"has_slot_regions": True}
        request |= {"consumer_host": "decode", "consumer_rpc_port": 1}
        c._execute_chunked_transfer(request, state)
        assert state.source_safe()
    assert log == ["event", "pages", "slot", True] * 2
    d, last = decode.model_runner, prefill[1].model_runner
    assert torch.equal(d.dspark_ring_kv[:, 6], last.dspark_ring_kv[:, 3])
    assert torch.equal(d.dspark_ring_tag[:, 6], last.dspark_ring_tag[:, 3])
    assert torch.equal(d.mamba_v_cache[3:, 6], last.mamba_v_cache[:, 3])
    first = prefill[0].model_runner
    assert torch.equal(d.mamba_v_cache[:3, 6], first.mamba_v_cache[:, 3])


def test_a_wider_decode_gets_its_own_heads_of_the_ring(tp, prefill):
    """TP1 prefill to a TP2 decode rank: the ring's K and V rows are cut by KV
    head, the tags go whole."""
    decode = side(tp, layers=KDA_LAYERS, slots=4, tp_size=2, seed=7)
    for rank, stage in enumerate(prefill):
        c = connector(stage.tensors, pp_rank=rank, pp_size=2)
        assert send(c, decode, 2, 1, tp_rank=1, tp_size=2)
    d, last = decode.model_runner, prefill[1].model_runner
    half = KV_HEADS // 2
    assert torch.equal(d.dspark_ring_kv[:, 1], last.dspark_ring_kv[:, 2, :, half:])
    assert torch.equal(d.dspark_ring_tag[:, 1], last.dspark_ring_tag[:, 2])
    assert torch.equal(d.mamba_v_cache[3:, 1], last.mamba_v_cache[:, 2, HEADS // 2 :])


def test_only_the_drafters_stage_publishes_the_ring(prefill):
    first, last = (stage.tensors for stage in prefill)
    kda = 5 * 3 + 1
    assert len(first.slot_regions) == kda
    assert len(last.slot_regions) == kda + 2 * 2 + 1
    assert not any(
        r.semantic_role == types_.DRAFT_RING_ROLE for r in first.slot_regions
    )
    # After every KDA group and the cursor, where a PP=1 decode has them.
    assert last.slot_region_consumer_indices[kda:] == list(range(31, 36))
    assert first.slot_region_tp_replicated == [False] * 15 + [True]
    assert last.slot_region_tp_replicated == [False] * 15 + [True] + [False] * 4 + [
        True
    ]
    for tensors in (first, last):
        for region, segs in zip(tensors.slot_regions, tensors.slot_region_tp_segments):
            assert segs is None or sum(segs) == region.unit_bytes


def test_a_prefill_without_the_ring_is_refused_by_a_decode_with_one(tp):
    decode = side(tp, layers=KDA_LAYERS, slots=4)
    stage = side(tp, layers=STAGE_KDA[1], slots=5, pp_size=2, ring=False)
    first = side(tp, layers=STAGE_KDA[0], slots=5, pp_size=2, ring=False)
    # An earlier stage has none to write and says nothing.
    assert send(connector(first.tensors, pp_rank=0, pp_size=2), decode, 0, 0)
    with pytest.raises(RuntimeError, match="must load the same DSpark drafter"):
        send(connector(stage.tensors, pp_rank=1, pp_size=2), decode, 0, 0)


def test_a_decode_without_the_ring_refuses_a_prefill_with_one(tp, prefill):
    decode = side(tp, layers=KDA_LAYERS, slots=4, ring=False)
    with pytest.raises(RuntimeError, match="Slot region map out of range"):
        send(connector(prefill[1].tensors, pp_rank=1, pp_size=2), decode, 0, 0)


# ---- which deployments may keep the ring, and where it lives --------------


def _runner(pp=1, connector=None, role="kv_producer", pcp=1, drafter=True):
    transfer = connector and {"kv_connector": connector, "kv_role": role}
    runner = SimpleNamespace(
        config=SimpleNamespace(
            pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp,
            kv_transfer_config=transfer or {},
        )
    )
    if drafter:
        runner.drafter = object()
    return runner


@pytest.mark.parametrize(
    "runner, refusal",
    [
        (_runner(), None),
        (_runner(connector="lmcache_offload"), None),
        (_runner(connector="mooncake", role="kv_consumer"), None),
        (_runner(pp=8, connector="mooncake"), None),
        (_runner(pp=8), "PP 8 without a P/D producer"),
        (_runner(connector="moriio", role="kv_consumer"), "P/D over moriio"),
        (_runner(pcp=2), "PCP 2"),
    ],
)
def test_the_deployments_that_may_keep_the_ring(runner, refusal):
    b = object.__new__(Builder)
    b.model_runner = runner
    b.slots_per_req = lambda: 1
    if refusal is None:
        b._check_window_ring()
    else:
        with pytest.raises(ValueError, match=refusal):
            b._check_window_ring()


@pytest.mark.parametrize(
    "runner, refusal",
    [
        (_runner(pp=8), None),
        (_runner(pp=8, pcp=2), "PCP 2"),
        (_runner(pp=8, connector="moriio", role="kv_consumer"), "P/D over moriio"),
    ],
)
def test_the_bench_switch_admits_pp_alone(monkeypatch, runner, refusal):
    """ATOM_BENCH_DSPARK_RING_PP lifts only the PP refusal."""
    monkeypatch.setenv("ATOM_BENCH_DSPARK_RING_PP", "1")
    test_the_deployments_that_may_keep_the_ring(runner, refusal)


@pytest.mark.parametrize("drafter", [False, True])
def test_a_stage_without_the_drafter_keeps_no_ring(monkeypatch, drafter):
    """`__init__` settles it before anything is sized; the draft's rows are
    counted out of the MLA pool on every stage alike."""
    ring = make_ring(4)
    monkeypatch.setattr(K3, "dspark_window_ring", lambda config: ring)

    class Tail:
        def __init__(self, model_runner):
            self.model_runner = model_runner

        def _global_num_draft_layers(self):
            return 5

    class B(K3._KimiMLAGDNCommon, Tail):
        _declare_draft_ctx_slots = lambda self, runner: None

    monkeypatch.setattr(
        K3.GDNStateMixin,
        "__init__",
        lambda self, model_runner: Tail.__init__(self, model_runner),
    )
    monkeypatch.setattr(B, "slots_per_req", lambda self: 1)
    b = B(_runner(pp=8, connector="mooncake", drafter=drafter))
    assert (b.window_ring is ring) == drafter
    assert (b.ring_planner is not None) == drafter
    assert b._ring_slot_regions() == (5 if drafter else 0)
    assert b._global_num_draft_layers() == 0
