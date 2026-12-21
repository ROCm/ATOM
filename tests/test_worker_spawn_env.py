# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPU environment a worker starts with (``atom.process_env.gpu_worker_env``)
and the three places that spawn GPU workers, each driven with a fake process
that records the environment at ``start()`` instead of spawning one."""

import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from atom import process_env
from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine import core_manager
from atom.model_engine import tp_multinode
from atom.model_engine.arg_utils import EngineArgs
from atom.process_env import gpu_worker_env, pageable_copy_env, scoped_env

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    import atom.model_engine.async_proc as async_proc_module

VAR = "HSA_USERPTR_FOR_PAGED_MEM"
# Set to 0 with the userptr variable by default (see gpu_worker_env).
SVM_VAR = "HSA_SVM_FOR_PAGED_MEM"
SDMA_VAR = "HSA_ENABLE_SDMA_RECOMMENDED_ENG"
# The real probe, which the autouse fixture below replaces.
_REAL_HAS_GFX1250 = process_env._has_gfx1250
# HIP's threshold for copying pageable host memory by registering its pages.
XFER = "GPU_PINNED_MIN_XFER_SIZE"
XFER_NEVER = str(4 * 1024 * 1024)


@pytest.fixture(autouse=True)
def _launcher_env(monkeypatch):
    # Not a gfx1250 node unless a test says so.
    monkeypatch.setattr(process_env, "_has_gfx1250", lambda: False)
    # setenv first: delenv of a variable that is not set records nothing, so
    # a value the code under test writes would outlive the test.
    for name in (VAR, SVM_VAR, XFER):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class _Recorder:
    """A multiprocessing context whose processes only note the value of the
    variable as ``start()`` is called."""

    def __init__(self):
        self.at_start = []
        self.xfer_at_start = []
        self.log_level_at_start = []
        self.sdma_at_start = []

    def Process(self, *args, **kwargs):
        recorder = self

        class _Process:
            name = kwargs.get("name")
            exitcode = None

            def start(self):
                recorder.at_start.append(os.environ.get(VAR))
                recorder.sdma_at_start.append(os.environ.get(SDMA_VAR))
                recorder.xfer_at_start.append(os.environ.get(XFER))
                recorder.log_level_at_start.append(os.environ.get("ATOM_LOG_LEVEL"))

            def is_alive(self):
                return True

        return _Process()

    def Barrier(self, parties):
        return None


# -- gpu_worker_env -----------------------------------------------------


def test_gpu_worker_env_defaults_to_gtt_backed_host_memory():
    assert gpu_worker_env() == {VAR: "0", XFER: XFER_NEVER}


def test_gpu_worker_env_keeps_the_launchers_value(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    assert gpu_worker_env() == {VAR: "1", XFER: XFER_NEVER}


def test_gpu_worker_env_turns_svm_paged_memory_off_on_gfx1250(monkeypatch):
    monkeypatch.setattr(process_env, "_has_gfx1250", lambda: True)
    assert gpu_worker_env() == {VAR: "0", SVM_VAR: "0", XFER: XFER_NEVER}


def test_gpu_worker_env_keeps_the_launchers_svm_value(monkeypatch):
    monkeypatch.setattr(process_env, "_has_gfx1250", lambda: True)
    monkeypatch.setenv(SVM_VAR, "1")
    assert gpu_worker_env()[SVM_VAR] == "1"


def test_has_gfx1250_reads_kfd_topology(monkeypatch, tmp_path):
    def node(name, version):
        d = tmp_path / name
        d.mkdir()
        text = f"cpu_cores_count 0\ngfx_target_version {version}\n"
        (d / "properties").write_text(text)

    def probe():
        paths = sorted(str(p / "properties") for p in tmp_path.iterdir())
        monkeypatch.setattr(process_env.glob, "glob", lambda pattern: paths)
        _REAL_HAS_GFX1250.cache_clear()
        return _REAL_HAS_GFX1250()

    node("0", 0)
    node("1", 90500)
    assert probe() is False
    node("2", 120500)
    assert probe() is True
    _REAL_HAS_GFX1250.cache_clear()


def test_pageable_copy_env_stages_every_pageable_copy():
    # HIP reads the threshold in MiB: 4 TiB, past any single copy.
    assert pageable_copy_env() == {XFER: XFER_NEVER}
    assert int(XFER_NEVER) << 20 == 4 << 40


def test_pageable_copy_env_keeps_the_launchers_value(monkeypatch):
    monkeypatch.setenv(XFER, "1")
    assert pageable_copy_env() == {XFER: "1"}
    assert gpu_worker_env()[XFER] == "1"


def test_gpu_worker_env_scoped_around_a_spawn(monkeypatch):
    with scoped_env(**gpu_worker_env()):
        assert os.environ[VAR] == "0"
    assert VAR not in os.environ
    monkeypatch.setenv(VAR, "1")
    with scoped_env(**gpu_worker_env()):
        assert os.environ[VAR] == "1"
    assert os.environ[VAR] == "1"


# -- AsyncIOProcManager --------------------------------------------------


@pytest.mark.parametrize("dwdp,sdma", [(False, None), (True, "0")])
def test_model_runner_workers_start_with_gtt_backed_host_memory(
    monkeypatch, dwdp, sdma
):
    """And, under DWDP, with ROCr's SDMA engine round-robin."""
    monkeypatch.delenv(SDMA_VAR, raising=False)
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
    config = SimpleNamespace(enable_dwdp=dwdp)
    manager = manager_cls(None, 2, "pkg.ModelRunner", config)
    try:
        assert recorder.at_start == ["0", "0"]
        assert recorder.sdma_at_start == [sdma, sdma]
        assert recorder.xfer_at_start == [XFER_NEVER] * 2
        assert VAR not in os.environ
        assert SDMA_VAR not in os.environ
        assert XFER not in os.environ
    finally:
        for sock in manager.side_kv_sockets:
            sock.close(linger=0)


# -- tp_multinode, a worker node's TP ranks -------------------------------


def test_a_worker_nodes_tp_ranks_start_with_gtt_backed_host_memory(monkeypatch):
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
    assert recorder.at_start == ["0"] * 4
    assert recorder.xfer_at_start == [XFER_NEVER] * 4
    assert VAR not in os.environ
    assert XFER not in os.environ


# -- the diffusion workers -------------------------------------------------


def test_diffusion_workers_start_with_gtt_backed_host_memory(monkeypatch):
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
    assert recorder.at_start == ["0", "0"]
    assert recorder.xfer_at_start == [XFER_NEVER] * 2
    # the worker's log level still reaches it beside the GPU environment
    assert recorder.log_level_at_start == ["DEBUG", "DEBUG"]
    assert VAR not in os.environ
