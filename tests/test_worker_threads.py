# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``cap_worker_threads``: a GPU worker of a multi-worker deployment runs ATen
on 4 intra-op threads unless the launcher set a thread count, and never on
more threads than torch already gives it."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter

import atom.utils
from atom.utils import numa_utils

with stubbed_aiter():
    from atom.model_engine import async_proc


def _config(tp=1, pcp=1, pp=1, dp=1, rapidserve=False):
    return SimpleNamespace(
        tp_world_size=tp,
        pcp_group_size=pcp,
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        enable_rapidserve=rapidserve,
    )


@pytest.fixture
def threads(monkeypatch):
    """torch's intra-op thread count, starting at a 118-core node's default."""
    state = {"n": 118}
    monkeypatch.setattr(numa_utils.torch, "get_num_threads", lambda: state["n"])
    monkeypatch.setattr(
        numa_utils.torch, "set_num_threads", lambda n: state.update(n=n)
    )
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    return state


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_config(tp=8), id="TP8"),
        pytest.param(_config(tp=2), id="TP2"),
        pytest.param(_config(dp=8), id="DP8 (DP attention's layout)"),
        pytest.param(_config(pcp=2), id="PCP2"),
        pytest.param(_config(pp=2), id="PP2"),
        pytest.param(
            _config(rapidserve=True), id="RapidServe TP1 (prefill + decode workers)"
        ),
    ],
)
def test_a_multi_worker_deployment_caps_at_four(threads, config):
    numa_utils.cap_worker_threads(config)
    assert threads["n"] == numa_utils.WORKER_INTRA_OP_THREADS == 4


@pytest.mark.parametrize("value", ["16", "+16", " 16 ", "16,2"])
@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_a_launcher_thread_count_chooses(threads, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 118


@pytest.mark.parametrize(
    "value", ["", "abc", "0", "-2", "\u00b2", "1_6", "\uff11\uff16", "0x10"]
)
def test_an_invalid_thread_count_still_caps(threads, monkeypatch, value):
    """OpenMP ignores these and torch takes its full default, so the cap
    applies."""
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 4


def test_a_lone_worker_keeps_its_threads(threads):
    numa_utils.cap_worker_threads(_config())
    assert threads["n"] == 118


def test_fewer_threads_are_not_raised(threads):
    threads["n"] = 2
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 2


def test_worker_start_caps_its_threads(monkeypatch):
    """A model-runner worker hands its config to the cap at start, before it
    builds anything (the rest of `AsyncIOProc.__init__` is cut off here)."""

    class Stop(Exception):
        pass

    seen = []

    def cap(config):
        seen.append(config)
        raise Stop

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: True)
    for name in (
        "worker_process_name",
        "set_process_title",
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "local_device_index",
        "numa_bind_to_node",
    ):
        monkeypatch.setattr(async_proc, name, lambda *a, **k: None)
    monkeypatch.setattr(async_proc, "cap_worker_threads", cap)
    config = _config(tp=8)
    with pytest.raises(Stop):
        async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", 0, None, None, config, rpc_output_addr="ipc://x"
        )
    assert seen == [config]


def test_worker_start_sets_the_blocking_sync_flag_before_its_runner(monkeypatch):
    """`maybe_set_hip_blocking_sync` runs before the worker's GPU setup and its
    runner (the rest of `AsyncIOProc.__init__` is cut off at the setup)."""
    import atexit

    class Stop(Exception):
        pass

    order = []

    def setup(**kwargs):
        order.append("setup")
        raise Stop

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: True)
    for name in (
        "worker_process_name",
        "set_process_title",
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "local_device_index",
        "numa_bind_to_node",
        "cap_worker_threads",
        "init_exit_handler",
        "PushSender",
        "quick_reduce_int4",
        "fly_ar_pull_default",
    ):
        monkeypatch.setattr(async_proc, name, lambda *a, **k: None)
    monkeypatch.setattr(atexit, "register", lambda f: None)
    monkeypatch.setattr(async_proc.MessageQueue, "create_from_handle", lambda *a: None)
    monkeypatch.setattr(
        async_proc, "maybe_set_hip_blocking_sync", lambda: order.append("flag")
    )
    monkeypatch.setattr(async_proc, "setup_model_runner_process", setup)
    monkeypatch.setattr(
        async_proc, "resolve_obj_by_qualname", lambda q: order.append("runner")
    )
    config = _config(tp=8)
    config.master_addr, config.port, config.mono_poll_sleep_units = "x", 1, 0
    with pytest.raises(Stop):
        async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", 0, None, None, config, rpc_output_addr="ipc://x"
        )
    assert order == ["flag", "setup"]
