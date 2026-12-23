# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where the host waits of atom/utils/host_wait.py run (from the P/D fork,
ported onto this tree's paths), on CPU: the Store fences, the state tier's staged
copies, the last PP stage's sampled ids, the PP stage gate, the worker's start,
the PP head's switch interval and the Mooncake send relay. Unset, each wait is
the `synchronize()` it was; set, it polls and never synchronizes."""

import ast
import inspect
import queue
import sys
import textwrap
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter

from atom.kv_transfer.offload import _offload_common
from atom.kv_transfer.offload import atom_lmcache_staging as lmc_staging
from atom.kv_transfer.offload.hybrid.kimi_k3 import staging as k3_staging
from atom.utils import host_wait
from atom.utils.h2d import PublicationOwner

_KNOBS = ("ATOM_HOST_WAIT_POLL_US", "ATOM_GATE_WAIT_POLL_US", "ATOM_HIP_BLOCKING_SYNC")


@pytest.fixture(autouse=True)
def _no_knobs(monkeypatch):
    for name in _KNOBS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sleeps(monkeypatch):
    slept = []
    monkeypatch.setattr(host_wait.time, "sleep", slept.append)
    return slept


@pytest.fixture(scope="module")
def engine_modules():
    """The real runner and PP engine core; AITER stood in for on a CPU job."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            pp_core=load("atom.model_engine.pp_engine_core"),
        )


@pytest.fixture
def runner_module(engine_modules):
    return engine_modules.runner


class FakeEvent:
    """Completes after `polls` queries; records how it was waited for."""

    def __init__(self, polls: int = 0, **kwargs):
        self.kwargs = kwargs
        self.polls = polls
        self.queries = 0
        self.synchronized = 0
        self.recorded_on = []

    def query(self) -> bool:
        self.queries += 1
        return self.queries > self.polls

    def synchronize(self) -> None:
        self.synchronized += 1

    def record(self, stream=None) -> None:
        self.recorded_on.append(stream)


class FakeStream:
    def __init__(self, name="stream"):
        self.name = name
        self.synchronized = 0

    def synchronize(self) -> None:
        self.synchronized += 1


def _events(monkeypatch, polls=2):
    """Every `torch.cuda.Event()` made from here on, each completing after
    `polls` queries."""
    made = []

    def event(**kwargs):
        made.append(FakeEvent(polls, **kwargs))
        return made[-1]

    monkeypatch.setattr(torch.cuda, "Event", event)
    return made


# -- the Store fences ----------------------------------------------------------


def test_a_store_fence_synchronizes_its_event_by_default(monkeypatch):
    made = _events(monkeypatch)
    stream = FakeStream()
    lmc_staging.fence_submitted_work(stream)
    [event] = made
    assert event.kwargs == {"blocking": False}
    assert event.recorded_on == [stream]
    assert (event.synchronized, event.queries, stream.synchronized) == (1, 0, 0)


def test_a_store_fence_polls_its_event_under_the_knob(monkeypatch, sleeps):
    """Every Store save and load fence: the recorded point, polled; neither the
    event nor the whole stream synchronized."""
    made = _events(monkeypatch, polls=2)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    stream = FakeStream()
    lmc_staging.fence_submitted_work(stream)
    [event] = made
    assert event.recorded_on == [stream]
    assert (event.synchronized, event.queries, stream.synchronized) == (0, 3, 0)
    assert sleeps == [0.0005] * 2


def test_a_save_fence_polls_under_the_knob(monkeypatch, sleeps):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    event = FakeEvent(polls=1)
    _offload_common.wait_save_fence(event)
    assert (event.synchronized, event.queries, sleeps) == (0, 2, [0.0005])


def test_a_save_fence_synchronizes_by_default():
    event = FakeEvent(polls=1)
    _offload_common.wait_save_fence(event)
    assert (event.synchronized, event.queries) == (1, 0)


def test_a_save_without_its_fence_still_fails_closed(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    with pytest.raises(ValueError, match="no producer fence"):
        _offload_common.wait_save_fence(None)


# -- the state tier's staged copies (`StagedTransfer`) -------------------------


def test_a_staged_copy_finishes_on_its_stream_by_default(monkeypatch):
    _events(monkeypatch)
    producer = FakeStream()
    k3_staging.StagedTransfer._finish(None, producer)
    assert producer.synchronized == 1


def test_a_staged_copy_polls_an_event_on_its_stream_under_the_knob(monkeypatch, sleeps):
    made = _events(monkeypatch, polls=2)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    producer = FakeStream()
    k3_staging.StagedTransfer._finish(None, producer)
    [marker] = made
    assert marker.recorded_on == [producer]
    assert (producer.synchronized, marker.synchronized, marker.queries) == (0, 0, 3)
    assert sleeps == [0.0005] * 2


def test_a_staged_copy_without_streams_waits_for_nothing(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    made = _events(monkeypatch)
    k3_staging.StagedTransfer._finish(None, None)
    assert made == []


def _device_transfer(monkeypatch):
    """A `StagedTransfer` whose object is on its own device: the direct path,
    which waits for `pack_stream` itself."""
    transfer = k3_staging.StagedTransfer("cuda:0", staging_buffer_bytes=64)
    state = SimpleNamespace(
        pack_stream=FakeStream("pack"),
        copy_stream=FakeStream("copy"),
        staging_buffer=SimpleNamespace(tensor=None, ready_event=None),
        stream_ctx=lambda stream: nullcontext(),
    )
    on_device = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"))
    monkeypatch.setattr(transfer, "_device_ctx", nullcontext)
    monkeypatch.setattr(transfer, "thread_state", lambda: state)
    monkeypatch.setattr(
        k3_staging, "memory_object_as_uint8", lambda obj, nbytes: on_device
    )
    drained = []
    monkeypatch.setattr(transfer, "_drain_device", lambda: drained.append(True))
    launched = []
    monkeypatch.setitem(
        sys.modules,
        "atom.kv_transfer.offload.dense.triton_kv_staging",
        SimpleNamespace(
            fused_unpack_chunk_major=lambda *args: launched.append(("unpack", args))
        ),
    )
    return transfer, state, launched, drained


def _copy(transfer, launched, direction):
    if direction == "pack":
        transfer._gather(16, object(), lambda dst: launched.append(("pack", dst)))
    else:
        transfer.unpack(object(), [torch.zeros(4, dtype=torch.int32)])


@pytest.mark.parametrize("direction", ["pack", "unpack"])
def test_a_direct_staged_copy_synchronizes_by_default(monkeypatch, direction):
    _events(monkeypatch)
    transfer, state, launched, drained = _device_transfer(monkeypatch)
    _copy(transfer, launched, direction)
    assert [kind for kind, _ in launched] == [direction]
    assert (state.pack_stream.synchronized, drained) == (1, [])


@pytest.mark.parametrize("direction", ["pack", "unpack"])
def test_a_direct_staged_copy_polls_under_the_knob(monkeypatch, sleeps, direction):
    """The state tier's loads (`unpack`) and stores (`pack`) onto a device
    object: the kernel's stream, waited for through an event recorded on it."""
    made = _events(monkeypatch, polls=1)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    transfer, state, launched, drained = _device_transfer(monkeypatch)
    _copy(transfer, launched, direction)
    [marker] = made
    assert marker.recorded_on == [state.pack_stream]
    assert (state.pack_stream.synchronized, marker.queries, sleeps) == (
        0,
        2,
        [0.0005],
    )
    assert drained == []


@pytest.mark.parametrize("direction", ["pack", "unpack"])
def test_a_failed_poll_drains_the_device_before_it_raises(monkeypatch, direction):
    """A wait that raises must not hand the slots back under a queued kernel:
    the device drains first, as when `synchronize()` raised."""

    class Lost(FakeEvent):
        def query(self):
            raise RuntimeError("device lost")

    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: Lost())
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    transfer, _state, launched, drained = _device_transfer(monkeypatch)
    with pytest.raises(RuntimeError, match="device lost"):
        _copy(transfer, launched, direction)
    assert drained == [True]


# -- the last PP stage's sampled ids --------------------------------------------


def _pending(runner_module, done):
    runner = SimpleNamespace(
        _pp_pending_out=[([4, 5], torch.tensor([9, 8]), done, None)],
    )
    return runner_module.ModelRunner.pp_collect_output(runner)


def test_the_last_stage_synchronizes_on_its_ids_by_default(runner_module):
    done = FakeEvent(polls=2)
    out = _pending(runner_module, done)
    assert out.token_ids == [(9,), (8,)]
    assert (done.synchronized, done.queries) == (1, 0)


def test_the_last_stage_polls_for_its_ids_under_the_knob(
    runner_module, monkeypatch, sleeps
):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    done = FakeEvent(polls=2)
    out = _pending(runner_module, done)
    assert (out.req_ids, out.token_ids) == ([4, 5], [(9,), (8,)])
    assert (done.synchronized, done.queries, sleeps) == (0, 3, [0.0005] * 2)


# -- the PP stage gate ------------------------------------------------------------


def test_a_runner_without_a_start_reads_no_gate_poll(runner_module):
    assert runner_module.ModelRunner._gate_wait_poll_us == 0


@pytest.mark.parametrize(
    ("pp", "value", "expected"),
    [(2, "500", 500), (4, None, 0), (2, "0", 0), (1, "500", 0)],
)
def test_the_gate_polls_only_under_pp(runner_module, monkeypatch, pp, value, expected):
    if value is not None:
        monkeypatch.setenv("ATOM_GATE_WAIT_POLL_US", value)
    config = SimpleNamespace(pipeline_parallel_size=pp)
    assert runner_module._stage_gate_poll_us(config) == expected


def test_a_malformed_gate_poll_fails_a_pp_runner_start(runner_module, monkeypatch):
    monkeypatch.setenv("ATOM_GATE_WAIT_POLL_US", "500us")
    config = SimpleNamespace(pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="ATOM_GATE_WAIT_POLL_US"):
        runner_module._stage_gate_poll_us(config)


def _call_lines(function) -> dict[str, int]:
    """The first line each function or method name is called on in `function`."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    lines: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            lines[name] = min(node.lineno, lines.get(name, node.lineno))
    return lines


def test_the_runner_start_reads_the_gate_poll_before_the_ring(runner_module):
    """`__init__` reads it once, ahead of the ring and the owners it gates."""
    lines = _call_lines(runner_module.ModelRunner.__init__)
    assert lines["_stage_gate_poll_us"] < lines["_init_forward_vars_ring"]


def test_the_runner_start_keeps_the_gate_poll_it_read(runner_module):
    """What `_stage_gate_poll_us` reads lands on the runner, where the gate
    reads it (`_gate_staging_reuse`): a bare call would leave the class's 0
    and the gate would never poll, with every gate test above still green."""
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(runner_module.ModelRunner.__init__))
    )
    targets = [
        ast.unparse(node.targets[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", None) == "_stage_gate_poll_us"
    ]
    assert targets == ["self._gate_wait_poll_us"]


def _gated_runner(runner_module, completion, poll_us):
    owner = PublicationOwner("cpu", completion)
    runner = SimpleNamespace(h2d_owner=owner, _gate_wait_poll_us=poll_us)
    runner_module.ModelRunner._gate_staging_reuse(runner)
    return owner


def test_the_gate_synchronizes_on_its_slot_by_default(runner_module):
    slot = FakeEvent(polls=2)
    owner = _gated_runner(runner_module, slot, 0)
    assert (slot.synchronized, slot.queries, owner.epoch) == (1, 0, 1)


def test_the_gate_polls_its_slot_under_the_knob(runner_module, sleeps):
    slot = FakeEvent(polls=2)
    owner = _gated_runner(runner_module, slot, 500)
    assert (slot.synchronized, slot.queries, sleeps) == (0, 3, [0.0005] * 2)
    assert owner.epoch == 1  # the epoch opens only after the wait


def test_a_gate_whose_poll_fails_leaves_the_owner_failed(runner_module):
    class Lost(FakeEvent):
        def query(self):
            raise RuntimeError("device lost")

    owner = PublicationOwner("cpu", Lost())
    runner = SimpleNamespace(h2d_owner=owner, _gate_wait_poll_us=500)
    with pytest.raises(RuntimeError, match="device lost"):
        runner_module.ModelRunner._gate_staging_reuse(runner)
    assert owner._state == "failed" and owner.epoch == 0


def test_other_owners_keep_synchronize(monkeypatch):
    """A begin() without a poll interval (warmup, capture, the plugins'
    owners) synchronizes, whatever the knobs say."""
    monkeypatch.setenv("ATOM_GATE_WAIT_POLL_US", "500")
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    slot = FakeEvent(polls=2)
    PublicationOwner("cpu", slot).begin()
    assert (slot.synchronized, slot.queries) == (1, 0)


# -- a model-runner worker's start ------------------------------------------------


def test_the_worker_sets_up_its_waits_after_the_thread_cap(monkeypatch):
    """Before anything that could make a GPU queue: the broadcast queue,
    `setup_model_runner_process` and the runner come after."""
    import atom.utils

    with stubbed_aiter():
        from atom.model_engine import async_proc

    class Stop(Exception):
        pass

    order = []

    def waits():
        order.append("waits")
        raise Stop

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: True)
    for name in (
        "worker_process_name",
        "engine_process_name",
        "set_process_title",
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "install_gc_pause_metrics",
        "local_device_index",
        "numa_bind_to_node",
    ):
        monkeypatch.setattr(async_proc, name, lambda *a, **k: None)
    monkeypatch.setattr(
        async_proc, "cap_worker_threads", lambda config: order.append("cap")
    )
    monkeypatch.setattr(async_proc, "setup_worker_host_waits", waits)
    monkeypatch.setattr(
        async_proc,
        "MessageQueue",
        SimpleNamespace(create_from_handle=lambda *a: order.append("queue")),
    )
    with pytest.raises(Stop):
        async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", 0, None, None, object(), rpc_output_addr="ipc://x"
        )
    assert order == ["cap", "waits"]


# -- the PP head's GIL switch interval ---------------------------------------------


@pytest.fixture
def head_loop(engine_modules):
    """`PPEngineCoreProc._head_busy_loop` on a head that stops at its first
    utility pass; the switch interval restored afterwards."""
    head_busy_loop = engine_modules.pp_core.PPEngineCoreProc._head_busy_loop

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    scheduler = SimpleNamespace(
        publish_kv_events=lambda: None,
        shutdown_kv_events=lambda: None,
        close_kv_connector=lambda: None,
    )
    head = SimpleNamespace(
        label="EngineCore_PP0",
        utility_handler=SimpleNamespace(process_queue=stop),
        utility_queue=None,
        scheduler=scheduler,
        runner_mgr=SimpleNamespace(call_func=lambda *a, **k: None),
        _drain_kv_work_at_exit=lambda: None,
    )
    before = sys.getswitchinterval()

    def run():
        with pytest.raises(Stop):
            head_busy_loop(head)
        return sys.getswitchinterval()

    yield run
    sys.setswitchinterval(before)


def test_the_head_keeps_cpythons_switch_interval_by_default(head_loop, monkeypatch):
    monkeypatch.delenv("ATOM_HEAD_SWITCH_INTERVAL", raising=False)
    before = sys.getswitchinterval()
    assert head_loop() == before


def test_the_head_takes_its_switch_interval(head_loop, monkeypatch):
    monkeypatch.setenv("ATOM_HEAD_SWITCH_INTERVAL", "0.001")
    assert head_loop() == pytest.approx(0.001)


@pytest.mark.parametrize("value", ["1ms", "nan", "-1"])
def test_a_malformed_switch_interval_fails_the_head(engine_modules, monkeypatch, value):
    """Before the loop starts, so the head fails at its start."""
    monkeypatch.setenv("ATOM_HEAD_SWITCH_INTERVAL", value)
    before = sys.getswitchinterval()
    with pytest.raises(ValueError, match="ATOM_HEAD_SWITCH_INTERVAL"):
        engine_modules.pp_core.PPEngineCoreProc._head_busy_loop(SimpleNamespace())
    assert sys.getswitchinterval() == before


# -- the Mooncake P/D send relay (not on the MoRIIO path) -------------------------


def _relay(events):
    from atom.kv_transfer.disaggregation.mooncake import send_process

    link = send_process.StageLink.__new__(send_process.StageLink)
    link._queue = queue.SimpleQueue()
    link._error = None
    sent = []
    link._to_child = SimpleNamespace(send=sent.append)
    for event in events:
        link.ready(event, [7])
    link._queue.put((send_process.STOP, None))
    link._relay_loop()
    assert link._error is None
    return sent


def test_the_send_relay_synchronizes_by_default():
    event = FakeEvent(polls=1)
    sent = _relay([event])
    assert (event.synchronized, event.queries, len(sent)) == (1, 0, 2)


def test_the_send_relay_polls_under_the_knob(monkeypatch, sleeps):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    event = FakeEvent(polls=1)
    sent = _relay([event])
    assert (event.synchronized, event.queries, sleeps) == (0, 2, [0.0005])
    assert len(sent) == 2


def test_the_send_process_sets_the_device_flag_before_its_first_queue():
    from atom.kv_transfer.disaggregation.mooncake import send_process

    source = textwrap.dedent(inspect.getsource(send_process.child_main))
    flag = source.index("maybe_set_hip_blocking_sync()")
    assert flag < source.index("torch.cuda.set_device(")
    assert flag < source.index("_open_views(")
