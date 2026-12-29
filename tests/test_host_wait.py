# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``atom/utils/host_wait.py`` and the waits that go through it: unset, each is
the ``synchronize()`` it was; with its interval set it polls and never
synchronizes."""

import ast
import pathlib
import queue
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter

from atom.kv_transfer.disaggregation.mooncake import send_process
from atom.kv_transfer.offload import _offload_common, atom_lmcache_staging
from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer
from atom.model_engine.output_transfer import D2HQueue
from atom.utils import host_wait
from atom.utils.h2d import PublicationOwner

HOST, GATE = "ATOM_HOST_WAIT_POLL_US", "ATOM_GATE_WAIT_POLL_US"
ROOT = pathlib.Path(__file__).parents[1]


class Event:
    """Completes after two queries; counts how it was waited for."""

    def __init__(self, **_):
        self.queries = self.synchronized = 0
        self.recorded_on = []

    def query(self):
        self.queries += 1
        return self.queries > 2

    def synchronize(self):
        self.synchronized += 1

    def record(self, stream=None):
        self.recorded_on.append(stream)

    def wait(self, stream=None):
        pass


class Lost(Event):
    def query(self):
        raise RuntimeError("device lost")


SYNCHRONIZED, POLLED = (1, 0), (0, 3)


def _waited(event):
    return event.synchronized, event.queries


@pytest.fixture(autouse=True)
def slept(monkeypatch):
    for name in (HOST, GATE):
        monkeypatch.delenv(name, raising=False)
    slept = []
    monkeypatch.setattr(host_wait.time, "sleep", slept.append)
    return slept


@pytest.fixture
def made(monkeypatch):
    """Every ``torch.cuda.Event`` made in the test."""
    made = []

    def event(**kwargs):
        made.append(Event(**kwargs))
        return made[-1]

    monkeypatch.setattr(torch.cuda, "Event", event)
    return made


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def _fence_submitted_work():
    atom_lmcache_staging.fence_submitted_work("stream")


def _producer_fence():
    _offload_common.wait_producer_fence(torch.cuda.Event(), "save")


def _send_relay():
    link = send_process.StageLink.__new__(send_process.StageLink)
    link._queue = queue.SimpleQueue()
    link._to_child = SimpleNamespace(send=lambda message: None)
    link.ready(torch.cuda.Event(), ["r"])
    link._queue.put((send_process.STOP, None))
    link._relay_loop()


@pytest.mark.parametrize("wait", [_fence_submitted_work, _producer_fence, _send_relay])
@pytest.mark.parametrize(
    "value, expected", [(None, SYNCHRONIZED), ("", SYNCHRONIZED), ("500", POLLED)]
)
def test_a_transfer_threads_wait(monkeypatch, made, slept, wait, value, expected):
    if value is not None:
        monkeypatch.setenv(HOST, value)
    monkeypatch.setenv(GATE, "7")  # the other interval
    wait()
    assert [_waited(event) for event in made] == [expected]
    assert slept == ([0.0005] * 2 if expected == POLLED else [])


def test_a_staged_copy_waits_for_its_stream(monkeypatch, made):
    stream = SimpleNamespace(synchronized=0)
    stream.synchronize = lambda: setattr(stream, "synchronized", 1)
    StagedTransfer._finish(None, stream)
    assert (stream.synchronized, made) == (1, [])

    stream.synchronized = 0
    monkeypatch.setenv(HOST, "500")
    StagedTransfer._finish(None, stream)
    [event] = made
    assert stream.synchronized == 0
    assert (event.recorded_on, _waited(event)) == ([stream], POLLED)


# Each module's waits that stay `synchronize()`: failure and clean-up paths.
_KEEPS_SYNCHRONIZE = {
    "disaggregation/mooncake/mooncake_connector.py": {"_post_queued_write_requests"},
    "offload/_offload_common.py": set(),
    "offload/atom_lmcache_staging.py": set(),
    "offload/hybrid/dsv4/connector.py": {
        "_finish_rejected_save",
        "_snapshot_reserved_slot_save",
        "_do_save_req",
    },
    "offload/hybrid/kimi_k3/staging.py": {"_drain_device"},
    "offload/kv_store/worker.py": {"_synchronize"},
}


@pytest.mark.parametrize("module", _KEEPS_SYNCHRONIZE)
def test_a_transfer_modules_waits_go_through_host_wait(module):
    """All but one in each function named above."""
    tree = ast.parse((ROOT / "atom/kv_transfer" / module).read_text())
    keeps = [
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "synchronize"
    ]
    assert sorted(keeps) == sorted(_KEEPS_SYNCHRONIZE[module])


@pytest.mark.parametrize("value, expected", [("0", SYNCHRONIZED), ("500", POLLED)])
def test_the_deferred_last_pp_stages_ids(monkeypatch, runner_module, value, expected):
    monkeypatch.setenv(HOST, value)
    ids = D2HQueue(None, "copy stream")
    copied = Event()
    ids._pending.append(
        SimpleNamespace(
            copy_done=copied,
            host=None,
            source=None,
            array_view=torch.tensor([9, 8]).numpy(),
        )
    )
    runner = SimpleNamespace(
        _pp_pending_out=[([4, 5], None)],
        tokenID_processor=SimpleNamespace(token_ids_cpu=ids),
    )
    output = runner_module.ModelRunner.pp_collect_output(runner)
    assert (output.req_ids, output.token_ids) == ([4, 5], [(9,), (8,)])
    assert _waited(copied) == expected


@pytest.mark.parametrize(
    "stages, value, expected",
    [(2, None, SYNCHRONIZED), (2, "500", POLLED), (1, "500", SYNCHRONIZED)],
)
def test_a_pp_stages_staging_gate(monkeypatch, runner_module, stages, value, expected):
    """Built and gated by the runner's own code: only a ring's slots poll."""
    if value is not None:
        monkeypatch.setenv(GATE, value)
    monkeypatch.setenv(HOST, "7")  # the other interval
    slots = [Event() for _ in range(stages)]
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.device = "cpu"
    runner._fv_ring = [{} for _ in slots]
    runner._fv_idx = stages - 1
    runner._fv_slot_events = slots if stages > 1 else None
    runner._stage_h2d_done = slots[0]
    runner._init_h2d_publication()
    runner._gate_staging_reuse()
    assert _waited(slots[-1]) == expected
    assert runner.h2d_owner.epoch == 1


def test_a_failed_poll_fails_the_owner():
    owner = PublicationOwner("cpu", Lost(), poll_us=500)
    with pytest.raises(RuntimeError, match="device lost"):
        owner.begin()
    assert not owner.can_begin and owner.epoch == 0


@pytest.mark.parametrize("name", [HOST, GATE])
@pytest.mark.parametrize("value", ["500us", "-1"])
def test_a_malformed_interval_fails_the_workers_start(monkeypatch, name, value):
    """`AsyncIOProc.__init__` reads both before it opens its queues."""
    import atom.utils

    with stubbed_aiter():
        from atom.model_engine import async_proc

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: True)
    for stub in (
        "worker_process_name",
        "set_process_title",
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "local_device_index",
        "numa_bind_to_node",
        "cap_worker_threads",
    ):
        monkeypatch.setattr(async_proc, stub, lambda *a, **k: None)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", 0, None, None, object(), rpc_output_addr="ipc://x"
        )
