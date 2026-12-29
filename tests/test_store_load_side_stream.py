# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_STORE_LOAD_SIDE_STREAM`: a Mooncake Store load is unpacked beside the
forward, once the passes that use a block it writes are done, and waits for no other.

The worker registers for real with a real `ModelRunner`'s bookkeeping, and loads what
it saved. The device's streams run nothing before the host waits for them, so a copy
that comes too early shows in what a pass reads, and a wait for too much in what ran."""

import json
import random
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as store_tests
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
from test_mooncake_store_offload import (
    BLOCK,
    CHUNK,
    PAGE_BLOCK_BYTES,
    FakeInPlaceCodec,
    _config,
    _extra,
    _load_req,
    _page_pattern,
    _registering_config,
    _save_req,
)

from atom.config import Config
from atom.kv_transfer.offload.kv_store.worker import KVStoreOffloadConnector
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.mooncake_store import worker as worker_mod
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateConnector,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.model_engine.page_unit_checkpoint import (
    CheckpointRestoreOp,
    CheckpointStoreOp,
)
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import StateMaintenanceOps

with stubbed_aiter():
    from atom.model_engine.pp_load_ahead import LoadAhead, _touched_by

# That module's fixtures, under names pytest finds them by here.
aiter_arch = store_tests.aiter_arch
cluster = store_tests.cluster
one_rank = store_tests.one_rank

SWITCH = "ATOM_STORE_LOAD_SIDE_STREAM"


class _Stream:
    """It runs nothing before the host waits for it."""

    def __init__(self):
        self.work, self.num_run = [], 0

    def put(self, run):
        self.work.append(run)

    def run(self, end):
        for run in self.work[self.num_run : end]:
            run()
        self.num_run = max(self.num_run, end)


class _Event:
    """`torch.cuda.Event`; one recorded without a stream is on the forward's."""

    def __init__(self, forward):
        self.stream, self.end = forward, 0

    def record(self, stream=None):
        self.stream = stream or self.stream
        self.end = len(self.stream.work)

    def query(self):
        return self.stream.num_run >= self.end

    def synchronize(self):
        self.stream.run(self.end)


class _Codec(FakeInPlaceCodec):
    """Its copies are work on the stream they are given."""

    bytes_per_block = PAGE_BLOCK_BYTES

    def gpu_to_chunk_major_device_buffer_prepared(self, *args, stream):
        copy = super().gpu_to_chunk_major_device_buffer_prepared
        stream.put(lambda: copy(*args, stream=stream))

    def chunk_major_device_buffer_to_gpu_prepared(self, *args, stream):
        copy = super().chunk_major_device_buffer_to_gpu_prepared

        def unpack():
            copy(*args, stream=stream)
            self.unpacked(self.calls[-1][1])

        stream.put(unpack)


def _pass(blocks=(), meta=None, remote=(), **ops):
    """A step's batch: a pass of one request over `blocks`, or metadata alone."""
    seqs = {}
    if meta is None:
        seq = Sequence(list(range(BLOCK * max(1, len(blocks)))), block_size=BLOCK)
        seq.block_table = list(blocks)
        seqs[seq.id] = seq
    return ScheduledBatch(
        seqs=seqs,
        num_scheduled_tokens=[1] * len(seqs),
        total_tokens_num=len(seqs),
        connector_meta_output=meta,
        remote_kv_block_ids=list(remote),
        state_maintenance_ops=StateMaintenanceOps(**ops) if ops else None,
    )


def _loads(blocks, hbm=0):
    """A step's metadata: the saved prompt's prefix goes into `blocks`."""
    blocks = list(blocks)
    meta = LMCacheOffloadMetadata()
    meta.requests = [_load_req("r", hbm=hbm, lmc=BLOCK * len(blocks), block_ids=blocks)]
    return meta


class _Server:
    """A runner and its Store worker over one device."""

    def __init__(self, runner, worker, codec, forward):
        self.runner, self.worker, self.codec = runner, worker, codec
        self.forward, self.read, self.unpacks = forward, {}, []

    def launch(self, name, batch):
        """The pass goes onto the forward's stream; it reads its blocks at its end."""
        used, kv = _touched_by(batch).blocks.tolist(), self.codec.kv
        self.forward.put(lambda: self.read.update({name: [kv.get(b) for b in used]}))
        self.runner._record_kv_cache_ready(batch)

    def load(self, meta):
        """Run `meta`'s load; the blocks of each unpack, and which passes the device
        had run by then."""
        self.codec.unpacked = lambda blocks: self.unpacks.append((blocks, [*self.read]))
        self.worker.start_load_kv(meta)
        self.worker._load_executor.submit(int).result()  # behind the load
        [load] = meta.requests
        assert self.worker.get_finished().finished_loading == {load.load_operation}
        first = load.load_spec.hbm_cached_tokens // BLOCK
        for i, block in enumerate(load.block_ids[first:], first):
            assert self.codec.kv[block] == _page_pattern(i)
        return self.unpacks


@pytest.fixture(scope="module")
def runner_class():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner").ModelRunner


@pytest.fixture
def make_server(cluster, one_rank, monkeypatch, runner_class):
    """A server whose Store holds the 128 chunks of one prompt."""
    built = []

    def build(worker_class=MooncakeStoreOffloadConnector, on="1", **config):
        monkeypatch.setenv(SWITCH, on)
        monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "1")
        forward, codec = _Stream(), _Codec()
        monkeypatch.setattr(torch.cuda, "Event", lambda **_: _Event(forward))
        monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream())
        monkeypatch.setattr(worker_mod, "build_mooncake_codec", lambda *_, **__: codec)
        runner = object.__new__(runner_class)
        runner._kv_pool_memory = lambda: SimpleNamespace(writes_issued=lambda: None)
        backend = SimpleNamespace(model_runner=runner)
        worker = worker_class(
            _config(extra=_extra(save_pool_mib=1, load_pool_mib=1), **config)
        )
        built.append(worker)
        worker.set_forward_stream(forward)
        worker.register_kv_caches({}, SimpleNamespace(state_backend=backend), 512)
        worker._do_save_req(_save_req("saved", 128 * CHUNK))
        assert worker.get_finished().finished_saving
        forward.work.clear()
        forward.num_run = 0
        return _Server(runner, worker, codec, forward)

    yield build
    for worker in built:
        worker.close()


# --- what a load waits for ------------------------------------------------------


@pytest.mark.parametrize("on", ["1", "0"])
def test_a_load_waits_only_for_the_passes_that_use_its_blocks(make_server, on):
    """An aborted request's next chunk still reads block 103, which the engine has
    given to a request that loads. The pass behind it is nothing to the load; in the
    forward's order, without the switch, it waits for that one as well."""
    server = make_server(on=on)
    server.launch("before", _pass([1, 2]))
    server.launch("aborted", _pass([7, 103]))
    server.launch("behind", _pass([3, 4]))
    server.load(_loads(range(100, 110)))
    assert server.read["aborted"] == [None, None]  # not what the load brought
    assert list(server.read) == ["before", "aborted"] + ["behind"] * (on == "0")


def test_no_load_waits_for_a_pass_over_other_blocks(make_server):
    """Nor for one that used its blocks and is done, nor before the first pass."""
    server = make_server()
    server.load(_loads(range(200, 210)))
    server.launch("done", _pass(range(100, 110)))
    server.forward.run(1)
    server.launch("other", _pass(range(90, 100)))
    server.load(_loads(range(100, 110)))
    assert list(server.read) == ["done"]


@pytest.mark.parametrize(
    "uses",
    [
        _pass([109]),
        _pass(remote=[109]),
        _pass(checkpoint_stores=(CheckpointStoreOp(0, (30, 109), 1, "l"),)),
        _pass(checkpoint_restores=(CheckpointRestoreOp(0, (109, 30), 1, "l"),)),
        _pass(block_copies=((109, 30),)),
        _pass(block_copies=((30, 109),)),
    ],
    ids=["table", "received", "image stored", "image restored", "copied", "written"],
)
def test_every_way_a_pass_uses_a_block_counts(make_server, uses):
    server = make_server()
    server.launch("uses", uses)
    server.launch("behind", _pass([3]))
    server.load(_loads(range(100, 110)))
    assert list(server.read) == ["uses"]


@pytest.mark.parametrize("seed", range(20))
def test_a_load_waits_up_to_the_last_pass_that_uses_its_blocks(make_server, seed):
    """Whatever runs: no pass reads what the load brought, and none launched behind
    the last one that uses a block of the load is waited for."""
    rnd, server = random.Random(seed), make_server()

    def some(most):
        return tuple(rnd.sample(range(80, 130), rnd.randint(1, most)))

    passes = []
    for name in range(12):
        ops = {}
        if rnd.random() < 0.3:
            ops["block_copies"] = (some(1) + some(1),)
        if rnd.random() < 0.3:
            ops["checkpoint_restores"] = (CheckpointRestoreOp(0, some(3), 1, "l"),)
        passes.append(_pass(some(3), **ops))
        server.launch(name, passes[-1])
    done = rnd.randrange(12)
    server.forward.run(done)
    server.load(_loads(range(100, 110)))
    uses = [bool({*range(100, 110)} & {*p.used_kv_blocks().tolist()}) for p in passes]
    last = max((name for name, used in enumerate(uses) if used), default=-1)
    assert list(server.read) == list(range(max(done, last + 1)))
    assert all(block is None for blocks in server.read.values() for block in blocks)


def test_no_block_is_nobodys(make_server):
    """NumPy reads an empty list as floats, which `np.isin` has no table for."""
    server = make_server()
    server.launch("uses", _pass([109]))
    server.worker._wait_for_block_users([])
    assert not server.read
    server.worker._wait_for_block_users([109])
    assert list(server.read) == ["uses"]


def test_each_window_waits_for_its_own_blocks(make_server):
    """Two windows of 64 chunks: a pass still uses a block of the second."""
    server = make_server()
    server.launch("uses", _pass([300, 9]))
    assert server.load(_loads(range(100, 356))) == [
        (list(range(100, 228)), []),
        (list(range(228, 356)), ["uses"]),
    ]


def test_the_part_in_hbm_is_shared_and_not_written(make_server):
    """A running request reads the prefix that the loading one shares with it."""
    server = make_server()
    server.launch("shares it", _pass(range(100, 104)))
    unpacks = server.load(_loads(range(100, 110), hbm=2 * CHUNK))
    assert unpacks == [(list(range(104, 110)), [])]


def test_all_load_threads_share_the_stream_made_at_registration(
    make_server, monkeypatch
):
    """A process has few hardware queues, and a stream too many shares the forward's."""
    server, made = make_server(), []
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: made.append(1))
    server.launch("other", _pass([1]))
    server.load(_loads(range(100, 110)))
    server.worker._do_load_req(_loads(range(200, 210)).requests[0])  # another thread
    assert len(server.unpacks) == 2 and server.read == {} and made == []


def test_a_load_that_comes_while_the_runner_is_inside_a_forward(make_server):
    """A stage's reader sends loads beside the forward being launched, which is not
    noted yet: the reader has compared it, and keeps back what it uses. A load it
    lets through still waits for the passes launched before."""
    server, sent = make_server(), []
    server.launch("aborted", _pass([101]))
    server.launch("behind", _pass([3]))
    server.forward.put(lambda: server.read.update(inside=None))
    batches = [
        _pass([7]),  # the runner is inside this one
        _pass(meta=_loads(range(100, 110))),
        _pass(meta=_loads(range(5, 15))),
    ]
    transport = SimpleNamespace(
        recv_metadata=lambda timeout_ms: batches.pop(0) if batches else None
    )
    reader = LoadAhead(transport, sent.append, BLOCK, rank=1)
    try:
        _launching, ahead, kept = [reader.recv_metadata(5000) for _ in range(3)]
    finally:
        reader.close()
    assert not ahead.connector_meta_output.requests
    assert kept.connector_meta_output.requests
    [early] = sent
    server.load(early)
    assert server.read == {"aborted": [None]}


# --- the runner's side ----------------------------------------------------------


def test_the_runner_keeps_the_passes_that_may_still_run(runner_class, monkeypatch):
    recorded, forward = [], _Stream()

    def event():
        recorded.append(_Event(forward))
        return recorded[-1]

    monkeypatch.setattr(torch.cuda, "Event", event)
    runner = object.__new__(runner_class)
    runner._kv_pool_memory = lambda: SimpleNamespace(writes_issued=lambda: None)
    server = _Server(runner, None, SimpleNamespace(kv={}), forward)
    server.launch("nobody asked", _pass([1]))
    assert recorded == []
    uses = runner.track_kv_blocks()
    for blocks in ([1, 2], [], [3]):  # the second is no use to anybody
        server.launch(str(blocks), _pass(blocks))
    assert [used.tolist() for _end, used in uses] == [[1, 2], [3]]
    assert [end for end, _used in uses] == recorded
    forward.run(2)
    server.launch("next", _pass([4]))
    assert [used.tolist() for _end, used in uses] == [[3], [4]]


# --- which loads stay where they were -------------------------------------------


def test_scattered_slots_still_go_through_the_forwards_stream(make_server):
    """No two free slots side by side: the block GPU connector stages the window, on
    the stream it is told, the forward's."""
    server, staged = make_server(), []
    pool, connector = server.worker._pool, server.worker._gpu_connector
    slots = pool.acquire("load", pool.capacity("load"))
    pool.release(slots[::2])
    pool.quarantine(slots[1::2], reason="test")
    assert connector._compute_stream_provider() is server.forward
    connector.batched_to_gpu = lambda slots, *_, **__: staged.append(len(slots))
    server.worker._do_load_req(_loads(range(100, 110)).requests[0])
    assert staged == [5] and server.unpacks == []


def test_a_store_that_does_not_ask_keeps_the_forwards_order(make_server):
    """The switch is the Mooncake Store's: another backend on the shared worker loads
    behind every pass, whatever the environment says."""

    class Other(MooncakeStoreOffloadConnector):
        register_kv_caches = KVStoreOffloadConnector.register_kv_caches

    server = make_server(Other)
    server.launch("other", _pass([1]))
    server.load(_loads(range(100, 110)))
    assert list(server.read) == ["other"] and server.runner._kv_block_uses is None


def test_the_state_tiers_worker_asks_too(make_server):
    model = SimpleNamespace(num_hidden_layers=4, model_type="kimi_linear")
    server = make_server(MooncakeStoreStateConnector, hf_config=model)
    server.launch("other", _pass([1]))
    server.load(_loads(range(100, 110)))
    assert server.read == {}


# --- servers it is not for ------------------------------------------------------


def _multi(*connectors):
    return {"kv_connector": "multi", "connectors": list(connectors)}


STORE = {
    "kv_connector": "mooncake_store",
    "kv_role": "offload",
    "kv_connector_extra_config": _extra(),
}
PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
UMBP = {
    "kv_connector": "umbp_pool",
    "kv_role": "offload",
    "kv_connector_extra_config": {"share_ratio": 0, "address": "unix:///tmp/umbp"},
}


def _server_config(transfer, arch="LlamaForCausalLM", rapidserve=False):
    return SimpleNamespace(
        kv_transfer_config=transfer,
        hf_config=SimpleNamespace(architectures=[arch]),
        enable_rapidserve=rapidserve,
    )


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        (_server_config({}), "only a Mooncake Store's loads"),
        (_server_config(PRODUCER), "only a Mooncake Store's loads"),
        (
            _server_config({"kv_connector": "lmcache_offload", "kv_role": "offload"}),
            "only a Mooncake Store's loads",
        ),
        (_server_config(UMBP), "only a Mooncake Store's loads"),
        (_server_config(STORE, rapidserve=True), "second process"),
        (_server_config(STORE), "persistent kernels, .* ATOM_MONO_ENABLE=0"),
        (
            _server_config(_multi(PRODUCER, STORE)),
            "a P/D prefill server decodes too.* ATOM_MONO_ENABLE=0",
        ),
    ],
    ids=["no tier", "no store", "lmcache", "umbp", "rapidserve", "mono", "mono on P"],
)
def test_a_server_it_is_not_for_is_refused(monkeypatch, config, reason):
    """A P/D prefill server is no exception: a request without a hand-off keeps its
    budget there and is decoded (`test_pd_producer_defer_output.py`)."""
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.delenv("ATOM_MONO_ENABLE", raising=False)
    with pytest.raises(ValueError, match=f"{SWITCH}: .*{reason}"):
        Config._check_load_side_stream(config)
    monkeypatch.setenv(SWITCH, "0")
    Config._check_load_side_stream(config)


with_a_store = pytest.mark.parametrize(
    "transfer", [_multi(PRODUCER, STORE), STORE], ids=["P/D prefill", "one server"]
)


@with_a_store
def test_a_server_it_is_for_starts(monkeypatch, transfer):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    Config._check_load_side_stream(_server_config(transfer))


@with_a_store
def test_a_drafters_persistent_kernel_counts_with_mono_off(monkeypatch, transfer):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    monkeypatch.delenv("ATOM_DSPARK_MARKOV_PERSISTENT", raising=False)
    config = _server_config(transfer, "MiniMaxM3SparseForCausalLM")
    with pytest.raises(ValueError, match="ATOM_DSPARK_MARKOV_PERSISTENT=0"):
        Config._check_load_side_stream(config)
    monkeypatch.setenv("ATOM_DSPARK_MARKOV_PERSISTENT", "0")
    Config._check_load_side_stream(config)


def test_the_config_of_a_server_refuses_by_itself(monkeypatch, tmp_path):
    """While it is built, so before a worker starts and a weight is read."""
    model = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
    (tmp_path / "config.json").write_text(json.dumps(model))
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    with atom_without_aiter() as load:
        config_class = load("atom.config").Config
        config_class(model=str(tmp_path), kv_transfer_config=STORE)
        with pytest.raises(ValueError, match="only a Mooncake Store's loads"):
            config_class(model=str(tmp_path))


def test_a_worker_that_cannot_ask_its_runner_is_refused(cluster, one_rank, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    worker = MooncakeStoreOffloadConnector(_registering_config())
    try:
        with pytest.raises(ValueError, match=f"{SWITCH}: .*no transfer tensors"):
            worker.register_kv_caches({}, num_blocks=8)
    finally:
        worker.close()
    assert cluster.stores == []  # before anything was opened
