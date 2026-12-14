# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_PD_STORE_LOCAL_LOAD: D loads its node's Store chunks, P sends the rest."""

import os
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter

from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
    _runs,
    store_plan,
)
from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from atom.kv_transfer.offload.kv_store.keys import chunk_hash_chain
from atom.utils import mooncake_hca

HERE = frozenset({"10.0.0.2"})


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


def _owners(table, world=2, chunk=32):
    return {"namespace": "ns", "world": world, "chunk_tokens": chunk, "owners": table}


def test_plan_keeps_each_ranks_chunks_on_this_node_past_the_prefix_cache():
    tokens = list(range(32 * 5 + 7))
    table = [
        ["10.0.0.2", "10.0.0.2"],  # within D's prefix cache
        ["10.0.0.2", "10.0.0.9"],
        ["10.0.0.9", None],
        ["10.0.0.2", "10.0.0.2"],
        [None, "10.0.0.2"],
    ]
    plan = store_plan(_owners(table), tokens, 32, block_size=16, hosts=HERE)
    assert plan["local"] == [[1, 3], [3, 4]]
    assert plan["hashes"] == chunk_hash_chain(tokens, 32, num_tokens=5 * 32).hex()
    assert (plan["namespace"], plan["world"], plan["chunk_tokens"]) == ("ns", 2, 32)


def test_plan_is_none_when_nothing_is_local_or_the_owners_do_not_fit():
    tokens = list(range(64))
    remote = [["10.0.0.9", "10.0.0.9"]] * 2
    assert store_plan(_owners(remote), tokens, 0, 16, hosts=HERE) is None
    # A chunk that is not a whole number of blocks.
    assert store_plan(_owners([["10.0.0.2"] * 2]), tokens, 0, 24, hosts=HERE) is None
    # A row for another world.
    assert store_plan(_owners([["10.0.0.2"]]), tokens, 0, 16, hosts=HERE) is None
    assert store_plan(None, tokens, 0, 16, hosts=HERE) is None


def test_chunks_group_into_runs():
    assert _runs([4, 1, 2, 7, 5]) == [(1, 3), (4, 6), (7, 8)]
    assert _runs([]) == []


def _consumer(monkeypatch):
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

    monkeypatch.setenv("ATOM_HOST_IP", "10.19.0.140")
    monkeypatch.setenv("ATOM_PD_WRITE_EVENT_FENCE", "0")
    monkeypatch.delenv("ATOM_MOONCAKE_IB_DEVICE", raising=False)
    monkeypatch.delenv("ATOM_PD_STORE_LOCAL_LOAD", raising=False)
    monkeypatch.setattr(mc.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mc, "gpu_pci_bdf", {0: "0000:65:00.0"}.__getitem__)
    monkeypatch.setattr(
        mooncake_hca, "rail_rdma_device", {"0000:65:00.0": "rdma2"}.__getitem__
    )
    monkeypatch.setattr(mooncake_hca, "ib_device_exists", lambda name: True)
    monkeypatch.setattr(
        mc, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1)
    )
    monkeypatch.setattr(
        mc, "get_dp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1)
    )
    original_listdir = os.listdir
    monkeypatch.setattr(
        os,
        "listdir",
        lambda path: (
            ["rdma2"]
            if str(path).startswith("/sys/class/infiniband/")
            else original_listdir(path)
        ),
    )
    original_check_output = subprocess.check_output
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, **kwargs: (
            "2: eth2 inet 10.103.40.121/31 scope global eth2\n"
            if cmd[:4] == ["ip", "-o", "-4", "addr"]
            else original_check_output(cmd, **kwargs)
        ),
    )
    engine = MagicMock()
    engine.initialize.return_value = 0
    engine.get_rpc_port.return_value = 16578
    monkeypatch.setattr(mc, "_MOONCAKE_AVAILABLE", True)
    monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
    monkeypatch.setattr(mc, "get_open_port", lambda: 41000)
    monkeypatch.setattr(mc.zmq, "Context", MagicMock())
    monkeypatch.setattr(mc, "ThreadPoolExecutor", MagicMock())
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_rank=0),
        pipeline_parallel_size=1,
        hf_config=SimpleNamespace(num_hidden_layers=2),
        kv_cache_block_size=16,
        decode_context_parallel_size=1,
        dcp_config=SimpleNamespace(interleave_size=1),
        kv_transfer_config={"kv_role": "kv_consumer", "protocol": "rdma"},
    )
    conn = mc.MooncakeConnector(config)
    conn._notification_port = 42000
    conn._send_on_socket = MagicMock()
    conn._write_thread = object()
    return mc, conn


class _Loader:
    """Stands in for `StoreLocalLoader`: every submitted plan loads `filled`."""

    def __init__(self, filled):
        self.filled = filled
        self.done = []
        self.submitted = []

    def submit(self, req_id, meta):
        self.submitted.append(req_id)
        self.done.append((req_id, meta, self.filled))
        return True

    def take_done(self):
        done, self.done = self.done, []
        return done


def _meta(plan=None):
    return ConnectorMetadata._build_req_meta(
        req_id="r0",
        local_block_ids=[10, 11, 12, 13, 14],
        kv_transfer_params={
            "remote_block_ids": [20, 21, 22, 23, 24],
            "remote_host": "10.19.0.113",
            "remote_handshake_port": 6301,
            "tp_size": 1,
            "transfer_id": 9,
            "num_computed_blocks": 1,
            "store_plan": plan,
        },
    )


def _posted(mc, conn):
    assert conn._post_queued_write_requests()
    _, (_, payload) = conn._send_on_socket.call_args.args
    return mc.msgpack.loads(payload)


def test_receive_waits_for_the_store_load_then_asks_p_for_the_rest(monkeypatch):
    mc, conn = _consumer(monkeypatch)
    monkeypatch.setattr(mc.torch.cuda, "synchronize", lambda *a: None)
    conn._store_loader = loader = _Loader({2, 3})
    md = SimpleNamespace(
        request_id_to_transfer_id={"r0": 9}, reqs_to_recv={"r0": _meta({"x": 1})}
    )

    conn.start_load_kv(md)
    # The first step only submits; the request goes out once the load ended.
    assert loader.submitted == ["r0"]
    assert not conn._write_queue
    conn.start_load_kv(SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv={}))
    request = _posted(mc, conn)
    assert request["dst_block_ids"] == [11, 14]
    assert request["src_block_ids"] == [21, 24]
    assert request["num_computed_blocks"] == 1
    assert request["src_keep_index"] == [0, 3]


def test_receive_without_a_plan_or_a_load_is_unchanged(monkeypatch):
    mc, conn = _consumer(monkeypatch)
    monkeypatch.setattr(mc.torch.cuda, "synchronize", lambda *a: None)
    conn._store_loader = _Loader(set())
    conn.start_load_kv(
        SimpleNamespace(
            request_id_to_transfer_id={"r0": 9}, reqs_to_recv={"r0": _meta()}
        )
    )
    request = _posted(mc, conn)
    assert request["dst_block_ids"] == [11, 12, 13, 14]
    assert request["src_keep_index"] is None


def test_loader_loads_each_run_and_reports_the_blocks_it_filled():
    import threading

    from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
        StoreLocalLoader,
    )

    loader = object.__new__(StoreLocalLoader)
    loader._results = results = {}
    loader._lock = threading.Lock()
    loader._done = []
    loader.block_size = 16
    loads = []

    def do_load(req):
        ls = req.load_spec
        loads.append((ls.hbm_cached_tokens, ls.lmcache_cached_tokens))
        # The second run's get fails: P sends those blocks instead.
        results[req.req_id] = ls.hbm_cached_tokens == 32

    loader._store = SimpleNamespace(chunk_size=32, _do_load_req=do_load)
    meta = SimpleNamespace(
        local_block_ids=list(range(10)),
        store_plan={"hashes": bytes(16 * 5).hex()},
    )
    loader._load("r0", meta, [1, 3, 4])
    assert loads == [(32, 64), (96, 160)]
    [(req_id, _, filled)] = loader.take_done()
    assert (req_id, filled) == ("r0", {2, 3})
    assert results == {}


# -- a PP x TP1 producer (pd_store.producer_pp_partition) ---------------------


def _unit(layer, field="kv", namespace="attn", dim=8, heads=None):
    from atom.kv_transfer.disaggregation.types import PageUnitSpec

    spec = PageUnitSpec(namespace, field, layer, dim, "fp8")
    if heads is None:  # replicated: the whole unit on every rank
        return spec, None, 32
    # Two head-major runs (say K of 64 B and a scale of 8 B per head).
    return spec, (heads, (64, 8)), heads * 72


def _producer_block(layers):
    """One P (TP1) block of `layers` units, as bytes; and per unit its parts:
    a per-head unit's two runs of 4 heads, a replicated unit whole."""
    import numpy as np

    rng = np.random.default_rng(0)
    parts, blocks = [], []
    for kind in layers:
        if kind == "heads":
            run0 = rng.integers(0, 256, (4, 64), dtype=np.uint8)
            run1 = rng.integers(0, 256, (4, 8), dtype=np.uint8)
            parts.append((run0, run1))
            blocks += [run0.ravel(), run1.ravel()]
        else:
            whole = rng.integers(0, 256, 32, dtype=np.uint8)
            parts.append(whole)
            blocks.append(whole)
    return np.concatenate(blocks), parts


@pytest.mark.parametrize("rank", [0, 1])
def test_stage_cuts_take_this_ranks_heads_of_each_stage_object(rank):
    import numpy as np

    from atom.kv_transfer.disaggregation.mooncake.store_local_load import stage_cuts

    # D at TP2 holds 2 of P's 4 KV heads; layers 0-1 on P stage 0, layer 2 on
    # stage 1, which also runs the draft: its object holds the draft's units
    # after layer 2's, whatever the draft layer's number (0 here).
    units = [
        _unit(0, heads=2),
        _unit(0, field="index"),
        _unit(1, heads=2),
        _unit(2, heads=2),
        _unit(0, namespace="draft", heads=2),
    ]
    cuts = stage_cuts(units, [2, 1], rank, 2)
    assert list(cuts) == [0, 1]
    assert cuts[1].pages == (3, 4)
    # Two units of 4 heads x 72 B on P, two of 2 heads here.
    assert (cuts[1].layout.source_bytes, cuts[1].layout.unit_bytes) == (576, 288)
    cut = cuts[0]
    assert cut.pages == (0, 1, 2)
    assert (cut.layout.source_bytes, cut.layout.unit_bytes) == (608, 320)

    block, (kv0, index0, kv1) = _producer_block(["heads", "index", "heads"])
    mine = slice(2 * rank, 2 * rank + 2)
    expected = np.concatenate(
        [
            kv0[0][mine].ravel(),
            kv0[1][mine].ravel(),
            index0,
            kv1[0][mine].ravel(),
            kv1[1][mine].ravel(),
        ]
    )
    got = np.concatenate([block[o : o + n] for o, n in cut.layout.segments])
    assert (got == expected).all()
    if rank == 1:  # rank 1's scales sit right before the index unit: merged
        assert cut.layout.segments == ((128, 128), (272, 48), (448, 128), (592, 16))


def test_a_draft_window_kept_out_of_the_objects_leaves_its_stage_out(monkeypatch):
    from atom.kv_transfer.disaggregation.mooncake.store_local_load import stage_cuts
    from atom.kv_transfer.offload.kv_store import layouts

    units = [_unit(0, heads=2), _unit(1, heads=2), _unit(1, namespace="dw", heads=2)]
    monkeypatch.setattr(layouts, "DRAFT_PAGE_NAMESPACE", "dw", raising=False)
    monkeypatch.setenv("ATOM_MOONCAKE_STORE_DRAFT_WINDOW", "1")
    assert list(stage_cuts(units, [1, 1], 0, 2)) == [0]
    monkeypatch.setenv("ATOM_MOONCAKE_STORE_DRAFT_WINDOW", "0")
    assert stage_cuts(units, [1, 1], 0, 2)[1].pages == (1, 2)


def test_stage_cuts_load_every_stage_without_a_draft_and_check_widths():
    from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
        producer_pp_partition,
        stage_cuts,
    )

    cuts = stage_cuts([_unit(0, heads=1), _unit(1, heads=1)], [1, 1], 0, 4)
    assert {s: c.pages for s, c in cuts.items()} == {0: (0,), 1: (1,)}
    assert cuts[1].layout.segments == ((0, 64), (256, 8))
    spec, runs, width = _unit(0, heads=2)
    with pytest.raises(ValueError):
        stage_cuts([(spec, runs, width + 4)], [1], 0, 2)
    assert producer_pp_partition({"pd_store.producer_pp_partition": [16, 12]}) == [
        16,
        12,
    ]
    assert producer_pp_partition({}) is None
    with pytest.raises(ValueError):
        producer_pp_partition({"pd_store.producer_pp_partition": [16, 0]})


def test_stage_loads_report_per_stage_blocks_and_drop_all_after_a_mark():
    import threading

    from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
        StoreLocalLoader,
    )

    loader = object.__new__(StoreLocalLoader)
    loader._lock = threading.Lock()
    loader._done = []
    loader.block_size = 16
    windows = []

    def window(meta, plan, hashes, stage, first, last, per_chunk):
        windows.append((stage, first, last))
        return (stage, first) != (1, 3)  # stage 1's chunk 3 is missing

    refusals = [None, None]
    pool = SimpleNamespace(window=lambda region, n: 3)  # 2 objects + scratch
    loader._store = SimpleNamespace(
        chunk_size=32,
        _registered=lambda: (pool, object(), None),
        _load_refusal=lambda client: refusals.pop(0),
        _pin_in_place_stream=lambda: None,
    )
    loader._load_stage_window = window
    meta = SimpleNamespace(
        local_block_ids=list(range(9)),  # 4 whole chunks of 2 blocks
        store_plan={"hashes": bytes(16 * 5).hex(), "namespace": "p", "world": 2},
    )
    loader._load_stages("r0", meta, {0: [0, 1, 2], 1: [3, 4]})
    assert windows == [(0, 0, 2), (0, 2, 3), (1, 3, 4)]
    [(_, _, loaded)] = loader.take_done()
    assert loaded == {0: set(range(6)), 1: set()}

    refusals[:] = [None, "marked"]
    loader._load_stages("r1", meta, {0: [0]})
    [(_, _, loaded)] = loader.take_done()
    assert loaded == {}


def test_receive_asks_each_p_stage_for_the_blocks_its_objects_did_not_fill(
    monkeypatch,
):
    mc, conn = _consumer(monkeypatch)
    monkeypatch.setattr(mc.torch.cuda, "synchronize", lambda *a: None)
    conn._store_loader = _Loader({0: {2, 3}, 1: set()})
    meta = _meta({"x": 1})
    meta.remote_pp_size = 2
    conn.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={"r0": 9}, reqs_to_recv={"r0": meta})
    )
    conn.start_load_kv(SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv={}))
    request = _posted(mc, conn)
    # Every stage gets the whole lists; each keeps its own indices.
    assert request["dst_block_ids"] == [11, 12, 13, 14]
    assert request["src_block_ids"] == [21, 22, 23, 24]
    assert request["src_keep_index"] is None
    assert request["stage_keep_index"] == [[0, 3], [0, 1, 2, 3]]
    assert conn._pending_recv_blocks["r0"] == [11, 12, 13, 14]


class _Landing:
    """Stands in for `LandingReceiver`: offers every stage a partition."""

    def __init__(self):
        self.begun = []

    def advertise(self, addr, num_stages):
        return {"epoch": 1, "base": 4096, "slot_bytes": 64, "slots": [0]}

    def begin(self, req_id, nonce, dst, stage_addrs, stage_dst_block_ids=None):
        self.begun.append((req_id, dst, sorted(stage_addrs), stage_dst_block_ids))


def test_landing_tracks_each_stages_own_pages_under_a_stage_keep_list(monkeypatch):
    mc, conn = _consumer(monkeypatch)
    monkeypatch.setattr(mc.torch.cuda, "synchronize", lambda *a: None)
    conn._landing, conn._landing_spec = (landing := _Landing()), None
    conn._store_loader = _Loader({0: {2, 3}, 1: {1, 2, 3, 4}})
    meta = _meta({"x": 1})
    meta.remote_pp_size = 2
    conn.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={"r0": 9}, reqs_to_recv={"r0": meta})
    )
    conn.start_load_kv(SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv={}))
    assert conn._post_queued_write_requests()
    requests = [
        mc.msgpack.loads(call.args[1][1])
        for call in conn._send_on_socket.call_args_list
    ]
    assert len(requests) == 2 and all("mla_landing" in r for r in requests)
    assert all(r["stage_keep_index"] == [[0, 3], []] for r in requests)
    # Stage 1 keeps no block: it sends only its write-done.
    assert landing.begun == [("r0", [11, 12, 13, 14], [0, 1], {0: [11, 14], 1: []})]


# -- store resume: a preempted request loads its prompt from the Store ---------

RESUME_EXTRA = (
    '{"mooncake_store.master": "127.0.0.1:50051", '
    '"mooncake_store.metadata": "http://127.0.0.1:8080/metadata", '
    '"mooncake_store.protocol": "tcp", "mooncake_store.chunk_tokens": 8, '
    '"mooncake_store.local_hostname": "127.0.0.1", '
    '"pd_store.producer_pp_partition": [1, 1]}'
)
BLOCK = 4
CHUNK = 8


class _Lookup:
    """Stands in for `StoreResumeLookup`: the Store holds `held` leading chunks."""

    def __init__(self, held):
        self.held = held
        self.asked = []

    def leading_chunks(self, namespace, world, hashes, chunks):
        self.asked.append((namespace, world, len(hashes), chunks))
        return min(self.held, chunks)


def _decode(monkeypatch, *, store=True):
    """A decode Scheduler over a real BlockManager and a Mooncake consumer
    built through `__init__`, as in production; prefix caching off."""
    from conftest import MockConfig

    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.scheduler import Scheduler

    monkeypatch.setattr(mc, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(mc, "get_open_port", lambda: 6400)
    if store:
        monkeypatch.setenv("ATOM_PD_STORE_LOCAL_LOAD", RESUME_EXTRA)
    else:
        monkeypatch.delenv("ATOM_PD_STORE_LOCAL_LOAD", raising=False)
    config = MockConfig(
        kv_cache_block_size=BLOCK,
        num_kvcache_blocks=128,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=256,
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_consumer"},
    )
    connector = mc.MooncakeConnectorScheduler(config)
    monkeypatch.setattr(
        "atom.utils.forward_context.get_kvconnector", lambda *args: connector
    )
    return Scheduler(config), connector


def _remote_receive(n_tokens=32):
    from atom.model_engine.sequence import Sequence

    seq = Sequence(list(range(100, 100 + n_tokens)), BLOCK)
    seq.kv_transfer_params = {
        "do_remote_prefill": True,
        "transfer_id": f"t-{seq.id}",
        "remote_block_ids": list(range(n_tokens // BLOCK)),
        "block_size": BLOCK,
        "dcp_size": 1,
        "remote_host": "127.0.0.1",
        "remote_port": 30000,
        "remote_handshake_port": 30000,
        "tp_size": 1,
        "remote_pp_size": 2,
        "first_token_id": 42,
        "store_owners": _owners([["10.0.0.9"] * 2] * 4, world=2, chunk=CHUNK),
    }
    return seq


def _received_then_preempted(sched, seq, generated=3):
    """`seq`'s P/D receive ends, it decodes `generated` tokens and is preempted."""
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import SequenceStatus

    sched.add(seq)
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    meta = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert not meta.store_resume
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={seq.id}))
    sched.schedule()
    # (b) A P/D receive jumps to its first decode, as before.
    assert seq.status == SequenceStatus.RUNNING and seq.prefill_completed
    assert seq.num_cached_tokens == 0 and seq.token_ids[-1] == 42
    for token in range(7, 7 + generated - 1):
        seq.append_token(token)
    sched.running.remove(seq)
    assert sched.preempt(seq)
    assert seq.status == SequenceStatus.WAITING and not seq.block_table


@pytest.mark.parametrize("loaded", [True, False])
def test_a_preempted_receive_loads_its_store_prefix_and_prefills_the_rest(
    monkeypatch, loaded
):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = lookup = _Lookup(held=3)
    seq = _remote_receive()
    _received_then_preempted(sched, seq)
    assert seq.kv_transfer_params["store_resume"] == {
        "namespace": "ns",
        "world": 2,
        "chunk_tokens": CHUNK,
    }
    num_tokens = seq.num_tokens
    assert num_tokens == 32 + 3

    batch, _ = sched.schedule()
    # (a) Parked for the Store load of chunks [0, 3) of every P stage.
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert lookup.asked == [("ns", 2, 16 * 4, 4)]
    meta = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert meta.store_resume and meta.local_block_ids == list(seq.block_table)
    assert meta.store_plan["local"] == [[0, 1, 2], [0, 1, 2]]
    assert meta.store_plan["hashes"] == (
        chunk_hash_chain(seq.token_ids[:32], CHUNK).hex()[: 3 * 32]
    )
    assert conn.resumes_prefill_after_load(seq)

    if loaded:
        out = KVConnectorOutput(finished_recving={seq.id})
    else:
        out = KVConnectorOutput(failed_recving={seq.id})
    sched._update_from_kv_xfer_finished(out)
    batch, seqs = sched.schedule()
    # A failed load is no abort: the request prefills from its HBM hit (0).
    assert seq.id in seqs and seq.status == SequenceStatus.RUNNING
    start = 3 * CHUNK if loaded else 0
    assert seq.num_cached_tokens == start
    assert batch.total_tokens_num_prefill == num_tokens - start
    assert sched._num_parked_remote_kv == 0


def test_a_resume_hit_leaves_the_state_rebuild_to_the_prefill(monkeypatch):
    from atom.model_engine.sequence import Sequence

    _, conn = _decode(monkeypatch)
    conn._store_resume_lookup = lookup = _Lookup(held=9)
    seq = Sequence(list(range(100, 132)), BLOCK, has_per_req_cache=True)
    for token in range(4):
        seq.append_token(token)
    seq.kv_transfer_params = {
        "store_resume": {"namespace": "ns", "world": 2, "chunk_tokens": CHUNK}
    }
    # (c) A ring of 12 tokens: the prefill starts 12 or more before the end,
    # on a chunk: 36 - 12 = 24, three chunks.
    conn._store_rebuild_tokens = 12
    assert conn.get_num_new_matched_tokens(seq) == (0, True)
    assert lookup.asked[-1][-1] == 3
    # A state the prefill cannot rebuild: no resume.
    conn._store_resume_hits.clear()
    conn._store_rebuild_tokens = None
    assert conn.get_num_new_matched_tokens(seq) == (0, False)
    assert len(lookup.asked) == 1


def test_a_resume_short_of_a_stage_window_fails_whole(monkeypatch):
    from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
        store_resume_loaded_whole,
    )
    from atom.kv_transfer.disaggregation.types import ReqMeta

    plan = {"chunk_tokens": 32, "local": [[0, 1], [0, 1]]}
    assert store_resume_loaded_whole(plan, {0: set(range(4)), 1: set(range(4))}, 16)
    # (c) Stage 1's second window did not load: the whole resume fails.
    assert not store_resume_loaded_whole(plan, {0: set(range(4)), 1: {0, 1}}, 16)
    assert not store_resume_loaded_whole(plan, {}, 16)

    _, conn = _consumer(monkeypatch)
    loader = _Loader({0: set(range(4)), 1: {0, 1}})
    loader.block_size = 16
    loader.submit_resume = lambda req_id, meta: loader.submit(req_id, meta)
    conn._store_loader = loader

    def resume(req_id):
        return ReqMeta(
            local_block_ids=list(range(4)),
            remote_block_ids=[],
            remote_host="",
            remote_port=0,
            remote_handshake_port=0,
            remote_engine_id="",
            tp_size=1,
            remote_dp_size=1,
            store_plan=plan,
            store_resume=True,
        )

    conn.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv={"r1": resume(1)})
    )
    out = conn.get_finished()
    assert out.failed_recving == {"r1"} and not out.finished_recving
    # Nothing is asked of P.
    assert not conn._write_queue
    loader.filled = {0: set(range(4)), 1: set(range(4))}
    conn.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv={"r2": resume(2)})
    )
    out = conn.get_finished()
    assert out.finished_recving == {"r2"} and not out.failed_recving


def test_a_loader_refuses_a_resume_a_stage_cannot_fill():
    from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
        StoreLocalLoader,
    )

    loader = object.__new__(StoreLocalLoader)
    loader._store = SimpleNamespace(chunk_size=32)
    loader._partition = [16, 16]
    loader._cuts = {0: object()}  # the last stage's objects fill nothing here
    loader._executor = MagicMock()
    meta = SimpleNamespace(
        store_plan={"chunk_tokens": 32, "world": 2, "local": [[0], [0]]}
    )
    assert not loader.submit_resume("r0", meta)
    loader._cuts = {0: object(), 1: object()}
    assert loader.submit_resume("r0", meta)
    assert loader._executor.submit.call_args.args[3] == {0: [0], 1: [0]}


def test_without_the_flag_a_preempted_receive_recomputes_as_before(monkeypatch):
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch, store=False)
    assert not conn.store_resumes
    seq = _remote_receive()
    _received_then_preempted(sched, seq)
    # (d) Nothing kept, nothing looked up: a local prefill from the start.
    assert "store_resume" not in seq.kv_transfer_params
    assert conn.get_num_new_matched_tokens(seq) == (0, False)
    batch, seqs = sched.schedule()
    assert seq.id in seqs and seq.status == SequenceStatus.RUNNING
    assert seq.num_cached_tokens == 0
    assert batch.total_tokens_num_prefill == seq.num_tokens
    assert not batch.connector_meta_output.reqs_to_recv


def test_the_resume_lookup_asks_each_ranks_pool_for_the_leading_run():
    from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
        StoreResumeLookup,
    )
    from atom.kv_transfer.offload.kv_store.keys import chunk_keys

    hashes = chunk_hash_chain(list(range(40)), 8)
    missing = set(chunk_keys("ns", 1, 2, hashes, 3, 4))
    calls = []

    class _Client:
        def exists(self, keys):
            calls.append(len(keys))
            return [0 if k in missing else 1 for k in keys]

    extra = {
        "mooncake_store.master": "127.0.0.1:50051",
        "mooncake_store.metadata": "http://127.0.0.1:8080/metadata",
        "mooncake_store.protocol": "tcp",
        "mooncake_store.local_hostname": "127.0.0.1",
    }
    lookup = StoreResumeLookup(extra, client_factory=lambda cfg, pool: _Client())
    # One shared pool: one call over both ranks' keys.
    assert lookup.leading_chunks("ns", 2, hashes, 5) == 3
    assert calls == [10]

    def broken(cfg, pool):
        raise RuntimeError("no master")

    lookup = StoreResumeLookup(extra, client_factory=broken)
    assert lookup.leading_chunks("ns", 2, hashes, 5) == 0


def test_a_store_resume_names_its_chunk_and_hit_for_the_hbm_lowering(monkeypatch):
    # An HBM hit off the Store's chunk grid made the resume recompute the
    # whole prompt; the scheduler lowers it to the floor given these.
    from atom.model_engine.sequence import Sequence

    _, conn = _decode(monkeypatch)
    seq = Sequence(list(range(100, 132)), BLOCK)
    assert conn.hbm_hit_chunk(seq) == 0 and conn.held_tier_hit(seq) == 0
    seq.kv_transfer_params = {
        "store_resume": {"namespace": "ns", "world": 2, "chunk_tokens": CHUNK}
    }
    assert conn.hbm_hit_chunk(seq) == 0  # no lookup answered yet
    conn._store_resume_hits[seq.id] = (3, 0.0, 4)
    assert conn.hbm_hit_chunk(seq) == CHUNK
    assert conn.held_tier_hit(seq) == 3 * CHUNK
    seq.kv_transfer_params["do_remote_prefill"] = True  # a P/D receive
    assert conn.hbm_hit_chunk(seq) == 0 and conn.held_tier_hit(seq) == 0


def test_the_scheduler_lowers_to_a_connectors_per_request_chunk():
    from atom.model_engine.scheduler import Scheduler

    calls = []
    sched = object.__new__(Scheduler)
    sched.kv_connector = SimpleNamespace(
        chunk_size=0,
        lowers_hbm_hit_to_chunk=False,
        hbm_hit_chunk=lambda seq: 256,
        held_tier_hit=lambda seq: 4096,
    )
    sched.block_manager = SimpleNamespace(
        lower_hit_to_chunk=lambda *a: calls.append(a[2:]) or True
    )
    assert sched._lower_hbm_hit_for_tier("seq", "probe")
    assert calls == [(256, 4096)]
    sched.kv_connector.hbm_hit_chunk = lambda seq: 0
    assert not sched._lower_hbm_hit_for_tier("seq", "probe")
