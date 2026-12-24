# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An in-process offload load writes KV blocks or a state slot off the forward's
stream, and their previous owner may still have a forward running that writes
them. Every load path waits for the forwards before its dispatch, on its own
thread, and fails when it cannot: the request re-prefills, under vLLM only with
`kv_load_failure_policy=recompute`.

The Mooncake Store's state tier is covered in `test_mooncake_store_state_tier`.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import pytest
import torch
from test_lmcache_offload_v4_page_slot import _load_request, _sidecar_blob
from test_lmcache_offload_v4_page_slot import _worker as _dsv4_worker
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.types import LoadOperationId, SaveOperationId
from atom.kv_transfer.offload.dense.connector import DenseOffloadConnector
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import KimiK3OffloadConnector
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier
from atom.kv_transfer.offload.hybrid.m3.connector import M3OffloadConnector
from atom.kv_transfer.offload.hybrid.qwen.connector import QwenOffloadConnector
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    SaveSpec,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector
from atom.plugin.vllm.kv_transfer.kda_state import KdaLoad, KdaStateTier

ONE_FENCE_TWO_LOADS = ["record", "submit", "submit"]


class _Event:
    def __init__(self, gpu: PendingForward) -> None:
        self._gpu = gpu
        self._stream = None
        gpu.events.append(self)

    def record(self, stream) -> None:
        if threading.get_ident() != self._gpu.runner:
            self._gpu.misuse.append("recorded off the runner thread")
        if self._gpu.fail_records:
            self._gpu.fail_records -= 1
            raise RuntimeError("sticky HIP error")
        self._stream = stream
        self._gpu.log.append("record")

    def synchronize(self) -> None:
        self._gpu.wait_for(self._stream)


class PendingForward:
    """A compute stream with a forward still running on it: `torch.cuda` events
    behave as on a device. `log` holds "record", "submit", "wait" and "write"."""

    def __init__(self, monkeypatch) -> None:
        self.runner = threading.get_ident()
        self.compute = object()
        self.events: list[_Event] = []
        self.log: list[str] = []
        self.writes: list = []
        # What broke the contract; every test asserts it stays empty.
        self.misuse: list[str] = []
        self.fail_records = 0
        self.fail_waits = False
        self._done = threading.Event()
        monkeypatch.setattr(torch.cuda, "Event", lambda *_, **__: _Event(self))
        monkeypatch.setattr(torch.cuda, "Stream", lambda *_, **__: object())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: self.compute)

    def finish(self) -> None:
        self._done.set()

    def wait_for(self, stream) -> None:
        self.log.append("wait")
        if self.fail_waits:
            raise RuntimeError("HIP error: an illegal memory access")
        if threading.get_ident() == self.runner:
            self.misuse.append("the runner thread waited")
        elif stream is not self.compute:
            # As on a device: an event nobody recorded, or recorded on another
            # stream, waits for no forward.
            self.misuse.append("waited on an event not behind the forward")
        elif not self._done.wait(WAIT_S):
            self.misuse.append("the forward never finished")

    def write(self, what) -> None:
        """A load writes `what`: KV blocks or a state slot."""
        self.log.append("write")
        self.writes.append(what)
        if not self._done.is_set():
            self.misuse.append(f"wrote {what} under the running forward")

    def watch(self, executor) -> None:
        """Log each job handed to a load executor."""
        submit = executor.submit

        def logged(*args, **kwargs):
            self.log.append("submit")
            return submit(*args, **kwargs)

        executor.submit = logged


def _config():
    return SimpleNamespace(
        kv_transfer_config={"kv_role": "offload"},
        kv_cache_block_size=4,
        decode_context_parallel_size=1,
        tensor_parallel_size=1,
        kv_progress_doorbell_addr=None,
    )


class _Engine:
    """LMCache: a `retrieve` writes the KV blocks it is handed."""

    gpu_connector = None

    def __init__(self, gpu) -> None:
        self.gpu = gpu
        self.stored = []
        self.unpinned = []

    def retrieve(self, _tokens, *, mask, block_ids, **_):
        self.gpu.write(("kv", tuple(block_ids)))
        return torch.ones_like(mask)

    def store(self, _tokens, *, req_id, **_):
        self.stored.append(req_id)

    def lookup_unpin(self, lookup_id) -> None:
        self.unpinned.append(lookup_id)


class _StateCodec:
    def __init__(self, gpu) -> None:
        self.gpu = gpu

    def get(self, _h, slot, deadline=None) -> bool:
        self.gpu.write(("state", slot))
        return True

    def close(self) -> None:
        pass


def _kv_load(req_id, block):
    return LMCacheReqMeta(
        req_id=req_id,
        token_ids=list(range(8)),
        block_ids=[block, block + 1],
        load_spec=LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=8, can_load=True),
        load_operation=LoadOperationId(req_id, 1),
    )


def _path(worker, gpu, metadata, *, ids, writes, dispatch, close=None, unpinned=()):
    return SimpleNamespace(
        worker=worker,
        gpu=gpu,
        metadata=metadata,
        ids=set(ids),
        writes=set(writes),
        dispatch=dispatch,
        close=close or worker.close,
        unpinned=set(unpinned),
    )


def _dense(gpu, cls):
    worker = cls(_config())
    worker.chunk_size = 8
    worker._engine = _Engine(gpu)
    gpu.watch(worker._load_executor)
    return worker


def _kv(gpu, cls):
    worker = _dense(gpu, cls)
    metadata = LMCacheOffloadMetadata()
    metadata.requests.extend([_kv_load("r1", 10), _kv_load("r2", 20)])
    return _path(
        worker,
        gpu,
        metadata,
        ids=[r.load_operation for r in metadata.requests],
        writes=[("kv", (10, 11)), ("kv", (20, 21))],
        dispatch=ONE_FENCE_TWO_LOADS,
        unpinned=["r1", "r2"],
    )


def _with_state_tier(gpu, cls):
    worker = _dense(gpu, cls)
    worker._state_tier = StateOffloadTier(_StateCodec(gpu))
    gpu.watch(worker._state_tier._load_executor)
    return worker


def _state(gpu, cls):
    metadata = LMCacheOffloadMetadata()
    metadata.state_loads = [("r1", 77, 3), ("r2", 78, 5)]
    return _path(
        _with_state_tier(gpu, cls),
        gpu,
        metadata,
        ids=["r1", "r2"],
        writes=[("state", 3), ("state", 5)],
        dispatch=ONE_FENCE_TWO_LOADS,
    )


def _joint(gpu, cls):
    """One request restoring both legs, each with a fence of its own."""
    metadata = LMCacheOffloadMetadata()
    metadata.requests.append(_kv_load("r1", 10))
    metadata.state_loads = [("r1", 77, 3)]
    return _path(
        _with_state_tier(gpu, cls),
        gpu,
        metadata,
        ids=[metadata.requests[0].load_operation],
        writes=[("state", 3), ("kv", (10, 11))],
        dispatch=["record", "submit", "record", "submit"],
        unpinned=["r1"],
    )


def _dsv4(gpu, *, page=False, slot=False):
    worker = _dsv4_worker([])
    worker._engine = _Engine(gpu)
    worker._slot_store.get_result = _sidecar_blob()
    scatter = worker._codec.scatter_slot

    def scatter_slot(row, group, **kwargs):
        gpu.write(("slot", group))
        return scatter(row, group, **kwargs)

    worker._codec.scatter_slot = scatter_slot
    worker._load_executor = ThreadPoolExecutor(max_workers=1)
    worker._save_executor = ThreadPoolExecutor(max_workers=1)
    gpu.watch(worker._load_executor)

    def close():
        worker._load_executor.shutdown(wait=True)
        worker._save_executor.shutdown(wait=True)
        # The loads' staging row came back, whatever became of them.
        assert worker._slot_admission.num_free == 1

    metadata = LMCacheOffloadMetadata()
    for req_id in (23, 24):
        request = _load_request(req_id=req_id, page=page)
        if not slot:
            request.slot_load_spec = None
        metadata.add_request(request)
    return _path(
        worker,
        gpu,
        metadata,
        ids=[23, 24],
        writes=[("kv", (20, 21))] * page + [("slot", 3)] * slot,
        dispatch=ONE_FENCE_TWO_LOADS,
        close=close,
        unpinned=["23", "24"],
    )


PATHS = {
    "dense": lambda gpu: _kv(gpu, DenseOffloadConnector),
    "m3": lambda gpu: _kv(gpu, M3OffloadConnector),
    "k3-kv": lambda gpu: _kv(gpu, KimiK3OffloadConnector),
    "qwen-kv": lambda gpu: _kv(gpu, QwenOffloadConnector),
    "k3-state": lambda gpu: _state(gpu, KimiK3OffloadConnector),
    "qwen-state": lambda gpu: _state(gpu, QwenOffloadConnector),
    "k3-joint": lambda gpu: _joint(gpu, KimiK3OffloadConnector),
    "dsv4-page": lambda gpu: _dsv4(gpu, page=True),
    "dsv4-slot": lambda gpu: _dsv4(gpu, slot=True),
    "dsv4-both": lambda gpu: _dsv4(gpu, page=True, slot=True),
}


@pytest.fixture(params=PATHS)
def path(request, monkeypatch):
    gpu = PendingForward(monkeypatch)
    built = PATHS[request.param](gpu)
    yield built
    gpu.finish()
    built.close()


def _finished(path):
    path.close()
    output = path.worker.get_finished()
    return output.finished_loading, output.failed_loading


def test_a_load_writes_nothing_until_the_forwards_before_it_finish(path):
    gpu = path.gpu
    path.worker.start_load_kv(path.metadata)
    # The dispatch came back with the forward still running; now each load
    # thread waits for it.
    lanes = path.dispatch.count("record")
    wait_until(
        lambda: gpu.log.count("wait") >= lanes or gpu.misuse or gpu.writes,
        "the loads' wait",
    )
    assert gpu.writes == [] and gpu.misuse == []
    gpu.finish()
    assert _finished(path) == (path.ids, set())
    assert set(gpu.writes) == path.writes and gpu.misuse == []
    # Recorded before the loads were handed over, once per leg.
    assert [e for e in gpu.log if e in ("record", "submit")] == path.dispatch
    assert len(gpu.events) == lanes


@pytest.mark.parametrize("broken", ["record", "wait"])
def test_a_load_that_cannot_be_fenced_fails_and_reports(path, broken):
    """With the forward still running throughout: nothing waits for it."""
    gpu = path.gpu
    gpu.fail_records = 1 << 30 if broken == "record" else 0
    gpu.fail_waits = broken == "wait"
    path.worker.start_load_kv(path.metadata)
    assert _finished(path) == (set(), path.ids)
    assert gpu.writes == [] and gpu.misuse == []
    # A failed load gives its tier entries back.
    assert set(path.worker._engine.unpinned) == path.unpinned


def _add_save(path):
    save = LMCacheReqMeta(
        req_id="saved",
        token_ids=list(range(8)),
        block_ids=[30, 31],
        save_spec=SaveSpec(skip_leading_tokens=0),
        save_operation=SaveOperationId("saved", 1),
    )
    path.metadata.requests.append(save)
    return save.save_operation


@pytest.mark.parametrize("save_first", [False, True])
@pytest.mark.parametrize("lost", [False, True])
def test_a_steps_dense_loads_and_saves_share_one_fence(monkeypatch, save_first, lost):
    """Whichever needs it first records it. Lost, it fails both, and each reports."""
    gpu = PendingForward(monkeypatch)
    path = _kv(gpu, DenseOffloadConnector)
    saved = _add_save(path)
    if save_first:
        path.metadata.requests.reverse()
    gpu.fail_records = int(lost)  # a second record would succeed
    path.worker.start_load_kv(path.metadata)
    assert len(gpu.events) == 1
    gpu.finish()
    path.close()
    output = path.worker.get_finished()
    assert output.finished_saving == {saved}
    assert path.worker._engine.stored == ([] if lost else ["saved"])
    assert (output.failed_loading if lost else output.finished_loading) == path.ids
    assert set(gpu.writes) == (set() if lost else path.writes) and gpu.misuse == []


@pytest.mark.parametrize("leg", ["dense", "k3-state", "dsv4-page", "plugin-kda"])
def test_a_lost_fence_is_logged_once_until_one_is_recorded(
    monkeypatch, caplog, request, leg
):
    gpu = PendingForward(monkeypatch)
    gpu.finish()
    if leg == "plugin-kda":
        connector = object.__new__(request.getfixturevalue("plugin_connector"))
        connector._kda_expect = set()
        connector._kda_tier = SimpleNamespace(submit_load=lambda *_: None)
        loads = SimpleNamespace(kda_loads=[KdaLoad("r1", 77, (3, 4), (10,))])
        dispatch, close = (lambda: connector._dispatch_kda_loads(loads)), None
    else:
        path = PATHS[leg](gpu)
        dispatch = lambda: path.worker.start_load_kv(path.metadata)
        close = path.close
    fence = "step fence" if leg == "dense" else "load fence"
    logged = []
    for failures in (1, 1, 0, 1):
        gpu.fail_records = failures
        dispatch()
        logged.append(caplog.text.count(f"{fence} creation failed"))
    if close:
        close()
    assert logged == [1, 1, 1, 2]


def test_a_lost_fence_of_one_leg_does_not_silence_the_others(monkeypatch, caplog):
    """The state leg records first. Its failures neither hide the KV leg's nor are
    re-armed by the KV leg's successes."""
    gpu = PendingForward(monkeypatch)
    gpu.finish()
    path = _joint(gpu, KimiK3OffloadConnector)
    logged = []
    for failures in (1, 1, 2, 2):
        gpu.fail_records = failures
        path.worker.start_load_kv(path.metadata)
        logged.append(
            [caplog.text.count(f"{x} fence creation failed") for x in ("load", "step")]
        )
    path.close()
    assert logged == [[1, 0], [1, 0], [1, 1], [1, 1]]


@pytest.mark.parametrize("leg", ["state", "dsv4"])
def test_a_lost_separate_load_fence_leaves_the_steps_save_alone(monkeypatch, leg):
    gpu = PendingForward(monkeypatch)
    if leg == "dsv4":
        path = _dsv4(gpu, page=True, slot=True)
    else:
        path = _state(gpu, KimiK3OffloadConnector)
    saved = _add_save(path)
    gpu.fail_records = 1  # the loads' fence, recorded first
    path.worker.start_load_kv(path.metadata)
    gpu.finish()
    path.close()
    output = path.worker.get_finished()
    assert output.failed_loading == path.ids and gpu.writes == []
    assert output.finished_saving == {saved}
    assert path.worker._engine.stored == ["saved"] and gpu.misuse == []


@pytest.mark.parametrize(
    "cls", [MooncakeStoreOffloadConnector, UMBPStoreOffloadConnector]
)
@pytest.mark.parametrize("on_forward_stream", [None, True, False])
def test_a_store_load_is_fenced_only_off_the_forwards_stream(
    monkeypatch, cls, on_forward_stream
):
    """The forward's stream, the default, already orders it behind the forwards
    enqueued before it. A worker may leave that stream on its own."""
    gpu = PendingForward(monkeypatch)
    worker = cls.__new__(cls)
    if on_forward_stream is not None:
        worker.STAGES_ON_FORWARD_STREAM = on_forward_stream
    worker._do_load, worker._do_save = True, False
    worker._lock, worker._inflight_jobs = threading.Lock(), {}
    jobs = []

    def submit(*args, **kwargs):
        jobs.append((args, kwargs))
        return Future()

    worker._load_executor = SimpleNamespace(submit=submit)
    load = _kv_load("r1", 10)
    metadata = LMCacheOffloadMetadata()
    metadata.requests.append(load)
    worker.start_load_kv(metadata)
    kwargs = {"producer_event": gpu.events[0]} if on_forward_stream is False else {}
    assert jobs == [((worker._guard, "load", worker._do_load_req, load), kwargs)]
    assert len(gpu.events) == len(kwargs)


def test_a_load_with_nothing_to_transfer_waits_for_nothing(monkeypatch):
    gpu = PendingForward(monkeypatch)
    worker = _dense(gpu, DenseOffloadConnector)
    load = _kv_load("r1", 10)
    load.load_spec.hbm_cached_tokens = 8
    metadata = LMCacheOffloadMetadata()
    metadata.requests.append(load)
    worker.start_load_kv(metadata)
    worker.close()
    assert worker.get_finished().finished_loading == {load.load_operation}
    assert "wait" not in gpu.log and gpu.writes == []


def test_a_dsv4_step_that_submits_no_load_records_no_fence(monkeypatch):
    gpu = PendingForward(monkeypatch)
    path = _dsv4(gpu, slot=True)
    path.worker.start_load_kv(LMCacheOffloadMetadata())
    # Without a staging row every SLOT load is rejected before the submit.
    row = path.worker._slot_admission.try_acquire()
    path.worker.start_load_kv(path.metadata)
    path.worker._slot_admission.release(row)
    assert _finished(path) == (set(), path.ids)
    assert gpu.events == [] and gpu.log == []


@pytest.fixture
def plugin_connector(monkeypatch):
    """The vLLM plugin's connector class, over stand-ins for the vLLM names its
    module imports where vLLM is not installed (the CPU CI job)."""
    package, name = "atom.plugin.vllm.kv_transfer", "connector"
    base = "vllm.distributed.kv_transfer.kv_connector.v1.base"
    stubbed = "vllm" not in sys.modules and importlib.util.find_spec("vllm") is None
    if stubbed:
        path = ""
        for part in base.split("."):
            path = f"{path}.{part}".lstrip(".")
            stub = ModuleType(path)
            stub.__path__ = []
            monkeypatch.setitem(sys.modules, path, stub)
        for cls in (
            "KVConnectorBase_V1",
            "KVConnectorMetadata",
            "KVConnectorRole",
            "KVConnectorWorkerMetadata",
            "SupportsHMA",
        ):
            setattr(stub, cls, type(cls, (), {}))
    module = importlib.import_module(f"{package}.{name}")
    yield module.AtomLMCacheOffloadConnector
    if stubbed:
        # The tests that need the real vLLM must not find this one.
        del sys.modules[f"{package}.{name}"]
        delattr(sys.modules[package], name)


@pytest.mark.parametrize("broken", [None, "record", "wait"])
def test_the_plugins_state_loads_wait_for_the_forwards_before_them(
    monkeypatch, plugin_connector, broken
):
    """vLLM holds a freed request's blocks back only in some roles, so the
    plugin's KDA leg fences its loads as the native state tier does."""
    gpu = PendingForward(monkeypatch)
    gpu.fail_records = int(broken == "record")
    gpu.fail_waits = broken == "wait"

    def get(_hash, block_ids):
        gpu.write(("state", block_ids))
        return True

    tier = KdaStateTier(SimpleNamespace(get=get))
    gpu.watch(tier._load_executor)
    connector = object.__new__(plugin_connector)
    connector._kda_tier = tier
    connector._kda_expect, connector._kda_dense_done = set(), set()
    connector._kda_results, connector._kda_join_waiting = {}, {}
    connector._kda_error_blocks, connector._kda_error_reqs = set(), set()
    connector._worker_state_load_failed = {}
    connector._dispatch_kda_loads(SimpleNamespace(kda_loads=[]))
    assert gpu.events == []
    loads = [KdaLoad("r1", 77, (3, 4), (10,)), KdaLoad("r2", 78, (5, 6), (20,))]
    try:
        connector._dispatch_kda_loads(SimpleNamespace(kda_loads=loads))
        if broken is None:
            wait_until(lambda: "wait" in gpu.log or gpu.writes, "the fence wait")
            # The KV half has landed; the requests stay parked for this one.
            assert gpu.writes == [] and connector._join_kda({"r1", "r2"}) == set()
            gpu.finish()
        tier.close()
    finally:
        gpu.finish()
    # Either way both requests wake, a failed one with the KV it invalidates.
    assert connector._join_kda({"r1", "r2"}) == {"r1", "r2"}
    assert connector._kda_expect == set()
    assert connector._kda_error_reqs == ({"r1", "r2"} if broken else set())
    assert connector._kda_error_blocks == ({10, 20} if broken else set())
    assert gpu.writes == ([] if broken else [("state", (3, 4)), ("state", (5, 6))])
    assert gpu.misuse == []
    dispatched = [e for e in gpu.log if e in ("record", "submit")]
    assert dispatched == ONE_FENCE_TWO_LOADS[broken == "record" :]
    assert len(gpu.events) == 1
