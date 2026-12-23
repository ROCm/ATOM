# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1's draft window kept as per-request state, in the UALink P/D
deployment that runs M3.1 without it today: P is a PP2 x TP1 kv_producer over
MoRI-IO's fabric in write mode, with the Mooncake Store beside it
(`ATOM_KV_OFFLOAD=mooncake_store`, protocol hip, 128-token chunks); D is a
DP4 x TP1 kv_consumer over the same fabric, with no offload.

What the Store's side of that composition does: it never refuses the window;
P runs the Store's state tier and D none; P's two stages take their parts of a
checkpoint image (stage 1 the ring, stage 0 nothing) under the keys the PP
head's lookup asks for; and a ring image goes out of the target's PAGE units
and comes back into another slot's ring byte for byte. And what D keeps: no
image of anything it receives, under the `--state-checkpoint-interval-tokens
-1` both sides run.

CPU only, on the fakes of `test_mooncake_store_offload` and the window builder
of `test_draft_window_state`.
"""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import ctypes
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from conftest import MockConfig
from test_draft_window_state import _builder
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    MASTER,
    METADATA,
    FakeStream,
    _config,
    aiter_arch,
    cluster,
)
from test_mooncake_store_state_tier import CpuStaged, QueuedDone

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    validate_multi_config,
)
from atom.kv_transfer.disaggregation.types import KVTransferRegion
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import state_tier as store_tier
from atom.kv_transfer.offload.mooncake_store import taint as taint_mod
from atom.kv_transfer.offload.mooncake_store.config import (
    StorePool,
    check_engine_compatibility,
    parse_mooncake_store_config,
    store_scheduler_class,
    store_worker_class,
)
from atom.model_engine import state_offload
from atom.model_engine.arg_utils import (
    compose_kv_offload_config,
    kv_offload_connector_config,
)
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
from atom.spec_decode import draft_window as dw

# The kit's kv-transfer-config of each side (`fab_env.sh`).
P_KV = {
    "kv_role": "kv_producer",
    "kv_connector": "moriio",
    "moriio_backend": "fabric",
    "moriio_mode": "write",
    "handshake_port": 6301,
}
D_KV = {**P_KV, "kv_role": "kv_consumer"}
# P's ATOM_KV_OFFLOAD_EXTRA_CONFIG: the Store's master and DRAM owner on D's
# tray, reached over UALink through Mooncake's device relay.
STORE_EXTRA = {
    "mooncake_store.protocol": "hip",
    "mooncake_store.master": MASTER,
    "mooncake_store.metadata": METADATA,
    "mooncake_store.local_hostname": "10.0.0.2",
    "mooncake_store.chunk_tokens": 128,
}
BLOCK = 128
# The layout id the two stages agree on (`_agree_pipeline_checkpoint_spec`).
JOINT = "pp2-joint:m31-window"


def _p_transfer_config() -> dict:
    """P's transfer config as its server builds it: the producer's
    `--kv-transfer-config` with ATOM_KV_OFFLOAD folded in beside it."""
    offload = kv_offload_connector_config("mooncake_store", json.dumps(STORE_EXTRA))
    return json.loads(compose_kv_offload_config(json.dumps(P_KV), offload))


def _m31(config, *, pp=1, tp=1, pp_rank=0):
    """`config` as an M3.1 engine whose DSpark draft (4 KV heads, a 4096-row
    sliding window) keeps that window as per-request state."""
    draft = SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"],
        sliding_window=4096,
        num_key_value_heads=4,
    )
    config.speculative_config = SimpleNamespace(
        draft_model_hf_config=draft, num_speculative_tokens=7
    )
    config.dspark = SimpleNamespace(draft_window_state=True)
    config.hf_config = SimpleNamespace(
        architectures=["MiniMaxM3ForCausalLM"],
        model_type="minimax_m3",
        num_hidden_layers=4,
    )
    config.kv_cache_block_size = BLOCK
    config.pipeline_parallel_size = pp
    config.tensor_parallel_size = tp
    config.parallel_config = SimpleNamespace(pipeline_parallel_rank=pp_rank)
    config.enable_rapidserve = False
    return config


def _p(pp_rank=0):
    """P stage `pp_rank`: PP2 x TP1, the producer and the Store in one `multi`."""
    return _m31(_config(kv_transfer_config=_p_transfer_config()), pp=2, pp_rank=pp_rank)


def _d():
    """D: the consumer alone. `Config` sees its -tp 4 before DP attention makes
    it four DP ranks of TP1 (`engine_core_mgr`)."""
    return _m31(_config(kv_transfer_config=dict(D_KV)), tp=4)


def _leaf(config, name):
    """`config` as `_build_subconnectors` hands it to the leaf `name`."""
    return dict(KVConnectorFactory.leaf_connectors(config))[name]


# --- the composition at startup ---------------------------------------------


def test_the_offload_fold_puts_the_store_beside_the_fabric_producer():
    p = _p()
    assert [name for name, _ in KVConnectorFactory.leaf_connectors(p)] == [
        "moriio",
        "mooncake_store",
    ]
    validate_multi_config(p.kv_transfer_config)  # one producer, one offload tier
    store = _leaf(p, "mooncake_store")
    cfg = parse_mooncake_store_config(store.kv_transfer_config)
    assert (cfg.protocol, cfg.chunk_tokens) == ("hip", BLOCK)
    # One shared pool: hip has no RDMA device to key per-NIC pools by.
    assert cfg.store_masters() == [StorePool(MASTER, METADATA)]
    # The M3 PAGE layout, a chunk of one 128-token block.
    check_engine_compatibility(cfg, store)
    assert KVConnectorFactory.offload_tier(p).load_chunk_tokens == BLOCK


def test_the_store_never_refuses_the_window():
    """P's offload leaf keeps the window on its own: whether P keeps it is its
    P/D leaf's answer alone."""
    store = _leaf(_p(), "mooncake_store")
    assert KVConnectorFactory.topology_keeps_draft_window_state(store)
    assert dw.draft_window_refusal(store) is None


def test_once_the_fabric_producer_moves_the_ring_both_sides_keep_the_window(
    monkeypatch,
):
    """MoRI-IO declares the ring for both sides as the kit configures them:
    protocol fabric in write mode (`moves_draft_window_state`). Nothing else
    in the deployment refuses it: not the Store beside P's producer, and not
    D's TP check, which reads -tp 4 against the draft's 4 KV heads."""
    monkeypatch.delenv("ATOM_MORIIO_MODE", raising=False)
    assert KVConnectorFactory.draft_window_state_blockers(_p()) == []
    assert dw.draft_window_refusal(_p()) is None
    assert dw.draft_window_refusal(_d()) is None


def test_p_runs_the_stores_state_tier_and_d_none():
    p, d = _p(), _d()
    tier = state_offload.state_tier_capability(p)
    # Its leaf is `offload`: P stores the images and loads them back.
    assert tier.can_store_state and tier.can_load_state, tier.reason
    # Stage 0 holds none of the ring and joins the checkpoints at no bytes
    # (`ModelRunner._agree_pipeline_checkpoint_spec` reads this).
    assert tier.keeps_empty_images
    store = _leaf(p, "mooncake_store")
    assert store_worker_class(store) is store_tier.MooncakeStoreStateConnector
    assert store_scheduler_class(store) is store_tier.MooncakeStoreStateScheduler
    # The joint KV-and-state load resumes on the Store's 128-token grid.
    assert state_offload.state_tier_chunk_tokens(p) == BLOCK
    none = state_offload.state_tier_capability(d)
    assert not none.hosts_state_tier
    assert "'moriio' hosts no state tier" in none.reason


# --- P's two stages ---------------------------------------------------------


class SegmentStaged(CpuStaged):
    """`CpuStaged`, also gathering raw segments (a window's image is read as
    `page_unit_segments`): one host copy a segment, in the order given."""

    def pack_segments(self, ptrs, sizes, dst):
        out, at = dst.tensor, 0
        for ptr, size in zip(ptrs.tolist(), sizes.tolist(), strict=True):
            ctypes.memmove(out.data_ptr() + at, ptr, size)
            at += size


def _with_spec(builder, spec):
    builder.model_runner.state_runtime = SimpleNamespace(checkpoint_spec=spec)
    builder.allocate_per_req_cache({STATE_SLOT_CLASS: 3})
    return builder


def _ring_stage():
    """P's last stage: the draft's ring, its images in two target PAGE regions
    of host memory, two units an image. Returns the builder and that memory."""
    builder = _builder()
    image = builder.checkpoint_image_bytes()
    unit = 3 * image // 4
    _with_spec(
        builder,
        PagedStateCheckpointSpec(
            page_unit_bytes=unit,
            slot_bytes=builder.ring_entry_bytes(),
            image_bytes=image,
            layout_id=JOINT,
            pipeline_units=2,
            pipeline_op_bytes=image,
            pipeline_holders=(1,),
        ),
    )
    for _, tensor in builder.kv_pool.region_tensors():
        tensor.view(torch.uint8).zero_()
    memory = torch.zeros(2, 10 * unit // 2, dtype=torch.uint8)
    builder._target_regions_cache = [
        KVTransferRegion(
            base_addr=int(region.data_ptr()),
            total_bytes=10 * unit // 2,
            unit_bytes=unit // 2,
        )
        for region in memory
    ]
    return builder, memory


def _empty_stage(spec):
    """P's first stage: the same state at no bytes (`stage_draft_state_builder`),
    under the units and op bytes the stages agreed on."""
    return _with_spec(
        _builder(pool=False),
        PagedStateCheckpointSpec(
            page_unit_bytes=spec.page_unit_bytes,
            slot_bytes=0,
            image_bytes=0,
            layout_id=spec.layout_id,
            pipeline_units=spec.pipeline_units,
            pipeline_op_bytes=spec.pipeline_op_bytes,
            pipeline_holders=spec.pipeline_holders,
        ),
    )


@pytest.fixture
def stage_worker(cluster, monkeypatch):
    """P stage `pp_rank`'s Store worker, its state tier built over `backend`."""
    monkeypatch.setattr(store_tier, "StagedTransfer", SegmentStaged)
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(
            get_tp_group=lambda: SimpleNamespace(world_size=1, rank_in_group=0)
        ),
    )
    built = []

    def build(pp_rank, backend, namespace):
        worker = store_tier.MooncakeStoreStateConnector(
            _leaf(_p(pp_rank), "mooncake_store")
        )
        client = store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTER,
            protocol="hip",
            rdma_devices="",
        )
        worker._client = client
        worker._taint_marker = taint_mod.TaintMarker(client)
        worker._namespace = namespace
        worker._codec = SimpleNamespace(device=torch.device("cpu"))
        worker._build_state_tier(SimpleNamespace(state_backend=backend))
        built.append(worker)
        return worker

    yield build
    for worker in built:
        worker.close()


def _head_scheduler(spec, *, slots=0):
    """The PP head's Store scheduler, bound as its engine binds it: the
    window's rebuild as `Config` derives it, ``slots`` live state slots."""
    scheduler = store_tier.MooncakeStoreStateScheduler(_leaf(_p(), "mooncake_store"))
    scheduler.bind_block_manager(
        SimpleNamespace(
            paged_state_checkpoints=SimpleNamespace(store=SimpleNamespace(spec=spec)),
            state_offload=state_offload.StateOffloadIndex(can_load=True),
            hash_block_size=BLOCK,
            state_rebuild=dw.state_rebuild(_p()),
            num_state_slots=slots,
        )
    )
    return scheduler


def test_p_stages_take_their_image_parts_under_the_keys_the_head_asks(
    stage_worker,
):
    """Stage 1 keeps the ring's images as worker 1 of 2, which is where the
    head's KV lookup looks for them; stage 0 answers for its part at no bytes."""
    ring, _memory = _ring_stage()
    spec = ring.model_runner.state_runtime.checkpoint_spec
    scheduler = _head_scheduler(spec)
    try:
        namespace = scheduler._namespace
        last = stage_worker(1, ring, namespace)
        codec = last._state_tier.codec
        assert isinstance(codec, store_tier.StoreStateCodec)
        # The Store's entry is the ring's published bytes: what a slot loads.
        assert codec.entry_bytes == spec.image_bytes
        prefix = store_tier.state_key_prefixes(namespace, 1, 2, JOINT)[0]
        assert codec.key(0xABC) == f"{prefix}/{0xABC:016x}"
        assert scheduler._lookup_client.backend.image_probe._prefixes == [prefix]
        first = stage_worker(0, _empty_stage(spec), namespace)
        assert isinstance(first._state_tier.codec, store_tier.NullStateCodec)
    finally:
        scheduler.close()


def test_a_ring_image_goes_out_of_the_target_units_and_into_another_slot(
    stage_worker, cluster
):
    """An image the runner copied into the target's PAGE units (in copy order,
    `page_unit_segments`) is the Store's object byte for byte, and a load
    writes it into another slot's ring (`state_entry_views`) as the source
    slot held it, and into no other slot."""
    ring, _memory = _ring_stage()
    generator = torch.Generator().manual_seed(0)
    for view in ring.state_entry_views(0):
        view.copy_(torch.randint(0, 256, view.shape, generator=generator).byte())
    image = torch.cat([v.clone() for v in ring.state_entry_views(0)])
    units = [4, 7]
    # The store copy `execute_paged_state_copies` makes on the device.
    ptrs, sizes = ring.page_unit_segments(units)
    at = 0
    for ptr, size in zip(ptrs.tolist(), sizes.tolist(), strict=True):
        ctypes.memmove(ptr, image[at : at + size].data_ptr(), size)
        at += size
    assert at == image.numel()

    codec = stage_worker(1, ring, "atomkv1-m31")._state_tier.codec
    assert codec.put(0xABC, units)
    assert cluster.objects[MASTER][codec.key(0xABC)] == bytes(image.tolist())
    assert codec.get(0xABC, 2)
    for got, want in zip(
        ring.state_entry_views(2), ring.state_entry_views(0), strict=True
    ):
        assert torch.equal(got, want)
    assert not any(view.any() for view in ring.state_entry_views(1))


def _store_image(ring, units, *, prefix_hash=-1):
    """Slot 0's ring, random, copied into the target's PAGE `units` as the
    runner's store copy does (`execute_paged_state_copies`); returns it."""
    import atom.spec_decode.draft_window_state as dws

    spec = ring.model_runner.state_runtime.checkpoint_spec
    generator = torch.Generator().manual_seed(0)
    for view in ring.state_entry_views(0):
        view.copy_(torch.randint(0, 256, view.shape, generator=generator).byte())

    def launch(descriptor, plan):
        for src, dst, size in descriptor.tolist():
            ctypes.memmove(dst, src, size)

    original = dws.launch_copy_descriptor
    dws.launch_copy_descriptor = launch
    try:
        ring.execute_paged_state_copies(
            [
                SimpleNamespace(
                    src_slot=0,
                    unit_ids=tuple(units),
                    total_bytes=spec.op_bytes,
                    layout_id=spec.layout_id,
                    prefix_hash=prefix_hash,
                )
            ],
            [],
        )
    finally:
        dws.launch_copy_descriptor = original
    return torch.cat([v.clone() for v in ring.state_entry_views(0)])


def _scatter_queued(worker, monkeypatch, *, ran=True):
    """The forward's stream for `worker`'s state loads, and their events."""
    worker._forward_stream = FakeStream()
    monkeypatch.setattr(
        store_tier.StoreStateCodec,
        "_record_done",
        staticmethod(lambda _s: QueuedDone(ran)),
    )
    return worker._forward_stream


def test_a_ring_image_loads_through_a_scatter_queued_on_the_forward_stream(
    stage_worker, cluster, monkeypatch
):
    """The last stage's load as it runs on P: the image gets into a load lane
    and its scatter is queued on the forward's stream; the ring it writes is
    the source slot's byte for byte, and no other slot's."""
    ring, _memory = _ring_stage()
    _store_image(ring, [4, 7])
    worker = stage_worker(1, ring, "atomkv1-m31")
    stream = _scatter_queued(worker, monkeypatch, ran=False)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [4, 7])
    assert codec.get(0xABC, 2)
    assert codec._staged.scattered == [stream] and stream.synchronized == 0
    for got, want in zip(
        ring.state_entry_views(2), ring.state_entry_views(0), strict=True
    ):
        assert torch.equal(got, want)
    assert not any(view.any() for view in ring.state_entry_views(1))
    assert codec.queued_scatters() == 1


@pytest.mark.parametrize("corrupt", [False, True])
def test_the_image_check_covers_a_store_load(
    stage_worker, cluster, monkeypatch, corrupt
):
    """`ATOM_STATE_IMAGE_VERIFY` sums a ring as the runner stores it; a Store
    load queued on the forward's stream is compared with those sums behind
    its scatter, and an image the Store returned changed is counted."""
    monkeypatch.setenv("ATOM_STATE_IMAGE_VERIFY", "1")
    ring, _memory = _ring_stage()
    assert ring._verify
    _store_image(ring, [4, 7], prefix_hash=0xABC)
    worker = stage_worker(1, ring, "atomkv1-m31")
    _scatter_queued(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [4, 7])
    if corrupt:
        objects = cluster.objects[MASTER]
        image = bytearray(objects[codec.key(0xABC)])
        image[-1] ^= 0xFF
        objects[codec.key(0xABC)] = bytes(image)
    assert codec.get(0xABC, 2)
    assert ring.loads_verified == 1 and ring.load_mismatches == int(corrupt)
    # An image this process never summed is counted apart.
    assert codec.put(0xDEF, [4, 7]) and codec.get(0xDEF, 1)
    assert ring.loads_verified == 1 and ring.loads_unverified == 1


def test_without_the_image_check_a_store_load_is_not_summed(
    stage_worker, cluster, monkeypatch
):
    monkeypatch.delenv("ATOM_STATE_IMAGE_VERIFY", raising=False)
    ring, _memory = _ring_stage()
    _store_image(ring, [4, 7], prefix_hash=0xABC)
    worker = stage_worker(1, ring, "atomkv1-m31")
    _scatter_queued(worker, monkeypatch)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [4, 7]) and codec.get(0xABC, 2)
    assert ring.loads_verified == ring.loads_unverified == 0


# --- P's saves -----------------------------------------------------------------


@pytest.mark.parametrize("uncapped", [False, True])
@pytest.mark.parametrize("env", [None, "4"])
def test_p_heads_kv_saves_and_its_windows_image_stores(
    cluster, monkeypatch, env, uncapped
):
    """P's PP head as its engine builds it: `multi` over the fabric producer and
    the Store's scheduler connector, PP2, the window kept on the Store, no early
    release. The window's image stores take PP2's bound of 4 until the head
    binds its block manager, then one a state slot (512), unless an operator's
    OFFLOAD_MAX_PENDING_SAVES=4 holds both at 4. KV saves: one a request in
    flight, under that same bound of 4, unless ATOM_STORE_UNCAPPED_SAVES lifts
    it and sends a save every batch, each held until its own report (an
    operator's 4 then counts saves)."""
    from atom.kv_transfer.disaggregation.multi import multi_connector
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    monkeypatch.setenv("ATOM_STORE_UNCAPPED_SAVES", "1" if uncapped else "0")
    monkeypatch.delenv("ATOM_STORE_WINDOW_STORES_PER_SLOT", raising=False)
    if env is None:
        monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", env)
    scheduler = KVConnectorFactory.create_connector(
        _leaf(_p(), "mooncake_store"), role="scheduler"
    )
    fabric = SimpleNamespace(
        is_offload=False, is_producer=True, cancels_undispatched_loads=False
    )
    monkeypatch.setattr(
        multi_connector,
        "_build_subconnectors",
        lambda config, role: [fabric, scheduler],
    )
    multi = multi_connector.MultiConnectorScheduler(SimpleNamespace())
    try:
        assert isinstance(scheduler, store_tier.MooncakeStoreStateScheduler)
        assert not scheduler._early_release
        assert scheduler._overlapping_saves is uncapped
        kv_cap = None if uncapped and env is None else 4
        assert scheduler._max_pending_saves == kv_cap
        engine = object.__new__(Scheduler)
        engine.kv_connector = multi
        assert engine._state_store_pending_cap() == 4  # before the bind
        multi.bind_block_manager(
            SimpleNamespace(
                paged_state_checkpoints=SimpleNamespace(
                    store=SimpleNamespace(
                        spec=SimpleNamespace(layout_id=JOINT, pipeline_holders=(1,))
                    )
                ),
                state_offload=state_offload.StateOffloadIndex(can_load=True),
                hash_block_size=BLOCK,
                state_rebuild=dw.state_rebuild(_p()),
                num_state_slots=512,
            )
        )
        assert engine._state_store_pending_cap() == (512 if env is None else 4)
        assert scheduler._max_pending_saves == kv_cap, "KV saves keep their own"
        # A 3-block prompt prefilled a block a batch.
        seq = SimpleNamespace(
            id=7,
            token_ids=list(range(3 * BLOCK)),
            num_prompt_tokens=3 * BLOCK,
            num_cached_tokens=0,
            block_table=[0, 1, 2],
            offload_loaded=False,
            offload_load_failed=False,
        )
        scheduler.update_state_after_alloc(seq)
        sent = []
        for end in (BLOCK, 2 * BLOCK, 3 * BLOCK):
            seq.num_cached_tokens = end
            meta = scheduler.build_connector_meta()
            sent += [r.save_operation for r in meta.requests]
        assert len(sent) == (3 if uncapped else 1)
        assert scheduler._saves_in_flight(str(seq.id)) == sent
        scheduler.request_finished(seq)
        for operation in reversed(sent):  # each completes on its own report
            assert scheduler.should_defer_free(seq)
            scheduler.process_completions(
                KVConnectorOutput(finished_saving={operation})
            )
        if not uncapped:  # the rest of the prompt goes out once the first reported
            [rest] = scheduler.build_connector_meta().requests
            assert rest.save_spec.skip_leading_tokens == BLOCK
            assert scheduler.should_defer_free(seq)
            scheduler.process_completions(
                KVConnectorOutput(finished_saving={rest.save_operation})
            )
        assert not scheduler.should_defer_free(seq)
    finally:
        scheduler.close()


def _p_window_block_manager(slots=8):
    """P's block manager over a draft window: PAGE checkpoints of the ring,
    and the state index its Store tier attaches."""
    spec = PagedStateCheckpointSpec(10, 25, JOINT, image_bytes=25)
    manager = BlockManager(
        MockConfig(
            kv_cache_block_size=4,
            num_kvcache_blocks=64,
            enable_prefix_caching=True,
            pool_entries={"state": slots},
            state_checkpoint_interval_tokens=-1,
            state_rebuild=StateRebuild(tokens=48, resume_read_tokens=40),
        ),
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
        ),
    )
    index = state_offload.StateOffloadIndex()
    manager.state_offload = index
    manager.paged_state_checkpoints.attach_offload(index)
    return manager, index


def test_a_passes_window_images_all_go_out_at_once_pinned(cluster, monkeypatch):
    """Every READY image a pass nominates is handed out in that pass, each
    pinned until its report, with none left waiting for HBM to evict it
    (as in the P/D fork)."""
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    monkeypatch.setenv("OFFLOAD_COPY_WORKERS", "1")
    manager, index = _p_window_block_manager()
    store = manager.paged_state_checkpoints.store
    for h in range(6):
        assert store.begin_store(1000 + h, src_slot=h) is not None
    store.complete_inflight()
    assert len(store.store_backlog) == 6
    scheduler = store_tier.MooncakeStoreStateScheduler(_leaf(_p(), "mooncake_store"))
    try:
        assert scheduler.max_pending_saves == 4  # max(2, 2 x 1) x PP2
        scheduler.bind_block_manager(manager)
        engine = object.__new__(Scheduler)
        engine.kv_connector = scheduler
        assert engine._state_store_pending_cap() == manager.num_state_slots == 8
        handed = manager.take_state_stores(engine._state_store_pending_cap())
        assert sorted(op.prefix_hash for op, _units in handed) == list(
            range(1000, 1006)
        )
        assert not store.store_backlog and index.stores_attempted == 6
        assert all(
            store.records[store.lookup(h)].pin_count == 1 for h in range(1000, 1006)
        )
        for op, _units in handed:
            manager.release_state_store_source(op)
            manager.settle_state_store(op, ok=True)
        assert not store.has_offload_pins()
        assert all(index.could_serve(h) for h in range(1000, 1006))
    finally:
        scheduler.close()


# --- D ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def moriio():
    """MoRI-IO's connector module, on the stand-ins: its import chain reaches
    `triton` (as `test_pd_receive_private_pages` loads it)."""
    with atom_under_stubs() as load:
        return load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


def _consumer(moriio, *, push=True, window=True):
    """D's MoRI-IO scheduler half as `__init__` leaves a write-mode consumer:
    `_push_skips_held` under ATOM_MORIIO_INCREMENTAL_PUSH (``push``), and with
    it `_state_moves_as_slots` when its state is the draft window's ring
    (``window``), which D's config moves over the fabric."""
    sched = object.__new__(moriio.MoRIIOConnectorScheduler)
    sched.__dict__.update(
        is_producer=False,
        hash_block_size=4,
        _push_skips_held=push,
        _state_moves_as_slots=bool(
            push
            and window
            and moriio.is_fabric_backend(D_KV)
            and moriio._keeps_draft_window(_d())
        ),
        _reqs_need_recv={},
        request_id_to_transfer_id={},
        transfer_id_to_request_id={},
        _block_manager=None,
    )
    return sched


def _d_block_manager(sched, *, interval=-1, window=True):
    """D's block manager over `sched`: a copy-checkpointed state, so a PAGE
    checkpoint coordinator, with the window's `state_rebuild` (`Config`'s for
    `draft_window_state`; None for another copy-checkpointed state)."""
    spec = PagedStateCheckpointSpec(10, 25, "dspark-window-v1:w40r3", image_bytes=25)
    bm = BlockManager(
        MockConfig(
            kv_cache_block_size=4,
            num_kvcache_blocks=64,
            enable_prefix_caching=True,
            pool_entries={"state": 4},
            state_checkpoint_interval_tokens=interval,
            state_rebuild=(
                StateRebuild(tokens=48, resume_read_tokens=40) if window else None
            ),
            kv_transfer_config=dict(D_KV),
        ),
        state_runtime=StateRuntime(
            transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
        ),
        kv_connector=sched,
    )
    sched.bind_block_manager(bm)
    return bm


def _receive(num_tokens):
    seq = Sequence(list(range(num_tokens)), 4, has_per_req_cache=True)
    seq.kv_transfer_params = {"do_remote_prefill": True}
    return seq


@pytest.mark.parametrize("interval", [-1, 8])
def test_d_images_what_it_receives_only_on_a_ladder(moriio, interval):
    """Under -1 only a prefill places an image (at a prompt's end, or at a
    refused hit's demand), and D prefills nothing it receives: its receive
    hashes the prompt (`register_received_prefix`) and decode keeps no
    checkpoint. With a ladder D would keep decode images nothing reads."""
    bm = _d_block_manager(_consumer(moriio), interval=interval)
    assert bm.state_offload is None  # no tier to store an image to
    seq = _receive(48)
    assert bm.receives_state_whole(seq)
    assert bm.allocate(seq, bm.can_allocate(seq))
    # The push landed (`Scheduler._update_waiting_for_remote_kv`).
    bm.register_received_prefix(seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    while seq.num_tokens < 64:
        seq.append_token(500 + seq.num_tokens)
        bm.may_append(seq)
        bm.hash_decode_blocks(
            seq, seq.num_tokens, next_forward_tokens=1, snapshot_step=0
        )
    ops = bm.take_state_maintenance_ops()
    assert not ops.checkpoint_restores
    assert bool(ops.checkpoint_stores) is (interval > 0)


@pytest.mark.parametrize(
    "push, everything, window, held",
    [
        (True, False, True, 12),
        (True, True, True, 12),
        (False, True, True, 0),
        (True, True, False, 0),
    ],
    ids=["window", "window-and-all", "switch-off", "another-copy-state"],
)
def test_d_keeps_the_prefix_it_holds_under_incremental_push(
    moriio, monkeypatch, push, everything, window, held
):
    """D builds a PAGE checkpoint coordinator for the window's copy state, yet
    under ATOM_MORIIO_INCREMENTAL_PUSH (the kit's D sets it) its receive keeps
    the prefix it holds, as a request without state does, with
    ATOM_MORIIO_INCREMENTAL_PUSH_ALL or without: the ring comes whole beside
    the pushed blocks. The probe, the allocation and the push agree on it
    (`_push_skips_held`); another copy-checkpointed state keeps the full push,
    even under ATOM_MORIIO_INCREMENTAL_PUSH_ALL."""
    monkeypatch.setenv("ATOM_MORIIO_INCREMENTAL_PUSH", "1" if push else "0")
    monkeypatch.setenv("ATOM_MORIIO_INCREMENTAL_PUSH_ALL", "1" if everything else "0")
    sched = _consumer(moriio, push=push, window=window)
    bm = _d_block_manager(sched, window=window)
    assert bm.paged_state_checkpoints is not None
    first = _receive(48)
    assert bm.allocate(first, bm.can_allocate(first))
    bm.register_received_prefix(first)
    turn = _receive(64)  # the same 48 tokens, then 16 more
    hit = bm.can_allocate(turn)
    assert hit == 12  # KV only: its producer supplies the state
    # A pool other pools read (UMBP; not D's) gives the receive its hit only
    # under ATOM_MORIIO_INCREMENTAL_PUSH_ALL (`receive_rewrites_prefix`).
    assert sched.receive_rewrites_prefix(turn) is not (everything and held > 0)
    assert sched.pd_receive_block_offset(turn, bm.num_pool_blocks(64), hit) == held
    # The scheduler lowers the hit to what the receive keeps
    # (`_lower_hbm_hit_for_receive`).
    assert bm.allocate(turn, held)
    sched.update_state_after_alloc(turn)
    assert turn.kv_transfer_params["num_computed_blocks"] == held
