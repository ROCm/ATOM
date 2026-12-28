# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPU environment a worker starts with (``atom.process_env.gpu_worker_env``)
and the three places that spawn GPU workers, each driven with a fake process
that records the environment at ``start()`` instead of spawning one."""

import ctypes
import multiprocessing
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine import core_manager
from atom.model_engine import tp_multinode
from atom.model_engine.arg_utils import EngineArgs
from atom.process_env import gpu_worker_env, pageable_copy_env, scoped_env

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    import atom.model_engine.async_proc as async_proc_module

SDMA_VAR = "HSA_ENABLE_SDMA_RECOMMENDED_ENG"
QUEUES_VAR = "GPU_MAX_HW_QUEUES"
USERPTR_VAR = "HSA_USERPTR_FOR_PAGED_MEM"
SVM_VAR = "HSA_SVM_FOR_PAGED_MEM"
# HIP's threshold for copying pageable host memory by registering its pages.
XFER = "GPU_PINNED_MIN_XFER_SIZE"
XFER_NEVER = str(4 * 1024 * 1024)
# What rocprofiler-register sets through C setenv as HIP initializes.
ROCPROF_VARS = ("ROCPROFILER_REGISTER_LIBRARY", "HSA_TOOLS_ROCPROFILER_V1_TOOLS")

_libc = ctypes.CDLL(None)
_libc.getenv.argtypes = [ctypes.c_char_p]
_libc.getenv.restype = ctypes.c_char_p
_libc.setenv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]


def _c_getenv(name):
    value = _libc.getenv(name.encode())
    return None if value is None else value.decode()


def _c_setenv(name, value):
    # As rocprofiler-register sets them: os.environ never sees these.
    assert _libc.setenv(name.encode(), value.encode(), 1) == 0


@pytest.fixture(autouse=True)
def _launcher_env(monkeypatch):
    # setenv first: delenv of a variable that is not set records nothing, so
    # a value the code under test writes would outlive the test.
    for name in (XFER, USERPTR_VAR, SVM_VAR):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    # The API server opened the GPU (``import aiter``) before it spawns.
    for name in ROCPROF_VARS:
        _c_setenv(name, "librocprofiler-sdk.so.1")
    yield
    for name in ROCPROF_VARS:
        os.environ.pop(name, None)
        os.unsetenv(name)


class _Recorder:
    """A multiprocessing context whose processes only note the value of the
    variable as ``start()`` is called."""

    def __init__(self):
        self.xfer_at_start = []
        self.log_level_at_start = []
        self.sdma_at_start = []
        self.queues_at_start = []

    def Process(self, *args, **kwargs):
        recorder = self

        class _Process:
            name = kwargs.get("name")
            exitcode = None

            def start(self):
                recorder.sdma_at_start.append(os.environ.get(SDMA_VAR))
                recorder.queues_at_start.append(os.environ.get(QUEUES_VAR))
                recorder.xfer_at_start.append(os.environ.get(XFER))
                recorder.log_level_at_start.append(os.environ.get("ATOM_LOG_LEVEL"))
                assert os.environ[USERPTR_VAR] == os.environ[SVM_VAR] == "0"
                assert [_c_getenv(name) for name in ROCPROF_VARS] == [None, None]

            def is_alive(self):
                return True

        return _Process()

    def Barrier(self, parties):
        return None


# -- gpu_worker_env -----------------------------------------------------


def test_gpu_worker_env_stages_pageable_copies_and_selects_gtt():
    assert gpu_worker_env() == {
        XFER: XFER_NEVER,
        USERPTR_VAR: "0",
        SVM_VAR: "0",
        **dict.fromkeys(ROCPROF_VARS),
    }


@pytest.mark.parametrize(
    "userptr,svm,worker_userptr,worker_svm",
    [
        (None, None, "0", "0"),
        (None, "0", None, "0"),
        (None, "1", None, "1"),
        ("0", None, "0", "0"),
        ("0", "0", "0", "0"),
        ("0", "1", "0", "1"),
        ("1", None, "1", None),
        ("1", "0", "1", "0"),
        ("1", "1", "1", "1"),
    ],
)
def test_gpu_worker_env_resolves_host_backing_as_a_pair(
    monkeypatch, userptr, svm, worker_userptr, worker_svm
):
    if userptr is not None:
        monkeypatch.setenv(USERPTR_VAR, userptr)
    if svm is not None:
        monkeypatch.setenv(SVM_VAR, svm)
    with scoped_env(**gpu_worker_env()):
        assert os.environ.get(USERPTR_VAR) == worker_userptr
        assert os.environ.get(SVM_VAR) == worker_svm
    assert os.environ.get(USERPTR_VAR) == userptr
    assert os.environ.get(SVM_VAR) == svm


@pytest.mark.parametrize(
    "engines,launcher,worker",
    [(2, None, "4"), (4, None, "5"), (8, None, "9"), (8, "5", "5")],
)
def test_dwdp_has_a_hardware_queue_per_stream(monkeypatch, engines, launcher, worker):
    """The forward's, one per peer and one more; HIP's own four at least."""
    monkeypatch.setenv(QUEUES_VAR, launcher or "")
    if launcher is None:
        monkeypatch.delenv(QUEUES_VAR)
    assert gpu_worker_env(dwdp_engines=engines)[QUEUES_VAR] == worker
    assert QUEUES_VAR not in gpu_worker_env()


def test_pageable_copy_env_stages_every_pageable_copy():
    # HIP reads the threshold in MiB: 4 TiB, past any single copy.
    assert pageable_copy_env() == {XFER: XFER_NEVER}
    assert int(XFER_NEVER) << 20 == 4 << 40


def test_pageable_copy_env_keeps_the_launchers_value(monkeypatch):
    monkeypatch.setenv(XFER, "1")
    assert pageable_copy_env() == {XFER: "1"}
    assert gpu_worker_env()[XFER] == "1"


def test_gpu_worker_env_scoped_around_a_spawn():
    with scoped_env(**gpu_worker_env()):
        assert os.environ[XFER] == XFER_NEVER
        assert os.environ[USERPTR_VAR] == os.environ[SVM_VAR] == "0"
    assert XFER not in os.environ
    assert USERPTR_VAR not in os.environ
    assert SVM_VAR not in os.environ


def _child_rocprofiler_env(queue):
    queue.put([os.environ.get(name) for name in ROCPROF_VARS])


def _spawned_child_rocprofiler_env():
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_child_rocprofiler_env, args=(queue,))
    proc.start()
    env = queue.get(timeout=120)
    proc.join(timeout=120)
    assert proc.exitcode == 0
    return env


def test_gpu_worker_spawns_without_the_rocprofiler_registration():
    # Set through C setenv, out of os.environ's sight, and still inherited.
    assert not any(name in os.environ for name in ROCPROF_VARS)
    assert all(_spawned_child_rocprofiler_env())
    with scoped_env(**gpu_worker_env()):
        assert _spawned_child_rocprofiler_env() == [None, None]
    # Put back on exit, as every scoped_env value is.
    assert [_c_getenv(name) for name in ROCPROF_VARS] == ["librocprofiler-sdk.so.1"] * 2


# -- AsyncIOProcManager --------------------------------------------------


@pytest.mark.parametrize("dwdp,sdma,queues", [(False, None, None), (True, "1", "9")])
def test_model_runner_workers_start_with_the_gpu_worker_env(
    monkeypatch, dwdp, sdma, queues
):
    """And, under DWDP, with the SDMA engine and hardware queues of its pulls."""
    monkeypatch.delenv(SDMA_VAR, raising=False)
    monkeypatch.delenv(QUEUES_VAR, raising=False)
    monkeypatch.setattr("torch.version.hip", "7.18.26481")
    recorder = _Recorder()
    manager_cls = async_proc_module.AsyncIOProcManager
    monkeypatch.setattr(async_proc_module, "get_mp_context", lambda: recorder)
    monkeypatch.setattr(
        async_proc_module,
        "MessageQueue",
        lambda *a, **k: SimpleNamespace(export_handle=lambda: None),
    )
    monkeypatch.setattr(async_proc_module, "init_exit_handler", lambda mgr: None)
    monkeypatch.setattr(async_proc_module, "BlockTableDeltaEncoder", lambda: None)
    monkeypatch.setattr("atexit.register", lambda *a, **k: None)
    for name in (
        "process_output_sockets",
        "process_kv_output_sockets",
        "process_rpc_output_sockets",
        "monitor_procs",
    ):
        monkeypatch.setattr(manager_cls, name, lambda *a, **k: None)
    monkeypatch.setattr(manager_cls, "_reply_addr", lambda self, i, host: f"ipc://{i}")
    config = SimpleNamespace(
        enable_dwdp=dwdp, parallel_config=SimpleNamespace(data_parallel_size=8)
    )
    manager = manager_cls(None, 2, "pkg.ModelRunner", config)
    try:
        assert recorder.sdma_at_start == [sdma, sdma]
        assert recorder.queues_at_start == [queues, queues]
        assert QUEUES_VAR not in os.environ
        assert recorder.xfer_at_start == [XFER_NEVER] * 2
        assert SDMA_VAR not in os.environ
        assert XFER not in os.environ
    finally:
        for sock in manager.side_kv_sockets:
            sock.close(linger=0)


# -- tp_multinode, a worker node's TP ranks -------------------------------


def test_a_worker_nodes_tp_ranks_start_with_the_gpu_worker_env(monkeypatch):
    import atom.config

    store = dist.TCPStore("127.0.0.1", 0, is_master=True)
    port = store.port
    info = {
        "proc_num": 8,
        "local_proc_num": 4,
        "engine_id": "e",
        "env": {},
        "args": (SimpleNamespace(parallel_config=SimpleNamespace()),),
        "handle": None,
        "runner": "pkg.ModelRunner",
        "kv_output_addrs": [None] * 8,
        "rpc_output_addrs": [None] * 8,
    }
    store.set(tp_multinode.BOOTSTRAP_KEY, pickle.dumps(info))
    recorder = _Recorder()
    monkeypatch.setattr(tp_multinode, "get_mp_context", lambda: recorder)
    monkeypatch.setattr(tp_multinode, "_supervise", lambda *a: 0)
    monkeypatch.setattr(tp_multinode, "_store", lambda ip, p, t: store)
    monkeypatch.setattr(atom.config, "get_hf_config", lambda *a, **k: None)
    args = EngineArgs(
        tensor_parallel_size=8,
        tensor_parallel_size_local=4,
        tensor_parallel_rank=4,
        data_parallel_master_ip="10.0.0.1",
        data_parallel_base_port=port,
    )
    with stubbed_aiter():
        assert tp_multinode.serve_remote_tp_ranks(args) == 0
    assert recorder.xfer_at_start == [XFER_NEVER] * 4
    assert XFER not in os.environ


# -- the diffusion workers -------------------------------------------------


def test_diffusion_workers_start_with_the_gpu_worker_env(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(core_manager.mp, "get_context", lambda method: recorder)
    config = DiffusionConfig(
        model_path="<test>",
        pipeline_class="tests.diffusion.test_framework._Pipeline",
        num_gpus=2,
        ulysses_degree=2,
        num_inference_steps=3,
        log_level="DEBUG",
    )
    manager = core_manager.DiffusionCoreManager(config)
    monkeypatch.setattr(manager, "_await_ready", lambda: None)
    monkeypatch.setattr(manager._output_thread, "start", lambda: None)
    try:
        manager.start()
    finally:
        for socket in [*manager._input_sockets, manager._output_socket]:
            socket.close(linger=0)
        manager.ctx.term()
    assert recorder.xfer_at_start == [XFER_NEVER] * 2
    # the worker's log level still reaches it beside the GPU environment
    assert recorder.log_level_at_start == ["DEBUG", "DEBUG"]
