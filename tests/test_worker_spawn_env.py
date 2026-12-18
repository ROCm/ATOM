# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPU environment a worker starts with (``atom.process_env.gpu_worker_env``)
and the three places that spawn GPU workers, each driven with a fake process
that records the environment at ``start()`` instead of spawning one."""

import logging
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
from atom.process_env import (
    gpu_worker_env,
    pageable_copy_env,
    scoped_env,
    torch_profiler_env,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    import atom.model_engine.async_proc as async_proc_module

# The real reader; the autouse fixture stands a fixed version in for it.
rocm_major_version = process_env.rocm_major_version

VAR = "HSA_USERPTR_FOR_PAGED_MEM"
# HIP's threshold for copying pageable host memory by registering its pages.
XFER = "GPU_PINNED_MIN_XFER_SIZE"
XFER_NEVER = str(4 * 1024 * 1024)
# rocprofiler-register's switch, which the ROCm 10 image sets to 0.
PROF = "ROCPROFILER_REGISTER_ENABLED"


@pytest.fixture(autouse=True)
def _launcher_env(monkeypatch):
    # setenv first: delenv of a variable that is not set records nothing, so
    # a value the code under test writes would outlive the test.
    for name in (VAR, XFER, PROF):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    # ROCm 7 unless a test says otherwise, whatever the host has installed.
    monkeypatch.setattr(process_env, "rocm_major_version", lambda: 7)


def _rocm_root(tmp_path, version):
    info = tmp_path / ".info"
    info.mkdir()
    (info / "version").write_text(version)
    return str(tmp_path)


def _no_pip_sdk(monkeypatch):
    def version(dist):
        raise process_env.importlib.metadata.PackageNotFoundError(dist)

    monkeypatch.setattr(process_env.importlib.metadata, "version", version)


class _Recorder:
    """A multiprocessing context whose processes only note the value of the
    variable as ``start()`` is called."""

    def __init__(self):
        self.at_start = []
        self.xfer_at_start = []
        self.log_level_at_start = []
        self.prof_at_start = []

    def Process(self, *args, **kwargs):
        recorder = self

        class _Process:
            name = kwargs.get("name")
            exitcode = None

            def start(self):
                recorder.at_start.append(os.environ.get(VAR))
                recorder.xfer_at_start.append(os.environ.get(XFER))
                recorder.log_level_at_start.append(os.environ.get("ATOM_LOG_LEVEL"))
                recorder.prof_at_start.append(os.environ.get(PROF))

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


def test_gpu_worker_env_leaves_host_memory_alone_on_rocm_10(monkeypatch):
    # ROCm 10's ROCr loads no code object under 0: a worker there keeps
    # whatever the launcher had, here nothing.
    monkeypatch.setattr(process_env, "rocm_major_version", lambda: 10)
    assert gpu_worker_env() == {XFER: XFER_NEVER}
    with scoped_env(**gpu_worker_env()):
        assert VAR not in os.environ


def test_gpu_worker_env_keeps_the_launchers_value_on_rocm_10(monkeypatch):
    monkeypatch.setattr(process_env, "rocm_major_version", lambda: 10)
    monkeypatch.setenv(VAR, "0")
    assert gpu_worker_env() == {VAR: "0", XFER: XFER_NEVER}


def test_gpu_worker_env_leaves_host_memory_alone_where_the_rocm_version_is_unknown(
    monkeypatch,
):
    # 0 would stop a ROCm 10 worker loading any kernel; its absence costs a
    # ROCm 7 worker only the compaction stalls.
    monkeypatch.setattr(process_env, "rocm_major_version", lambda: None)
    assert gpu_worker_env() == {XFER: XFER_NEVER}


@pytest.mark.parametrize(
    "version, major", [("10.3.0\n", 10), ("7.2.4", 7), ("", None), ("x.y", None)]
)
def test_rocm_major_version_reads_the_rocm_roots_info_file(
    monkeypatch, tmp_path, version, major
):
    _no_pip_sdk(monkeypatch)
    monkeypatch.setenv("ROCM_PATH", _rocm_root(tmp_path, version))
    assert rocm_major_version() == major


def test_rocm_major_version_is_none_without_the_info_file(monkeypatch, tmp_path):
    _no_pip_sdk(monkeypatch)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    assert rocm_major_version() is None


@pytest.mark.parametrize("sdk", ["10.3.0rc0", "10.3.0a20261118", "10.3.0"])
def test_rocm_major_version_prefers_the_pip_sdk(monkeypatch, tmp_path, sdk):
    # a venv on ROCm 10's pip SDK (a release candidate, a nightly, a GA) over a
    # host whose /opt/rocm is 7.2
    monkeypatch.setattr(
        process_env.importlib.metadata,
        "version",
        lambda dist: sdk if dist == "rocm-sdk-core" else "",
    )
    monkeypatch.setenv("ROCM_PATH", _rocm_root(tmp_path, "7.2.4"))
    assert rocm_major_version() == 10


def test_torch_profiler_env_turns_the_images_zero_back_on(monkeypatch, caplog):
    monkeypatch.setenv(PROF, "0")
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert torch_profiler_env() == {PROF: "1"}
    assert "queue signals" in caplog.text
    assert gpu_worker_env(torch_profiler=True)[PROF] == "1"
    # only a profiler run: a production run keeps the image's 0
    assert PROF not in gpu_worker_env()


@pytest.mark.parametrize("value", [None, "1", "true"])
def test_torch_profiler_env_leaves_anything_but_zero(monkeypatch, caplog, value):
    if value is not None:
        monkeypatch.setenv(PROF, value)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert torch_profiler_env() == {}
    assert caplog.text == ""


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


@pytest.mark.parametrize("torch_profiler", [False, True])
def test_model_runner_workers_start_with_gtt_backed_host_memory(
    monkeypatch, caplog, torch_profiler
):
    monkeypatch.setenv(PROF, "0")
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
    with caplog.at_level(logging.WARNING, logger="atom"):
        manager = manager_cls(
            None, 2, "pkg.ModelRunner", SimpleNamespace(), torch_profiler=torch_profiler
        )
    # one warning for the run, not one a worker
    assert caplog.text.count("torch profiler run") == (1 if torch_profiler else 0)
    try:
        assert recorder.at_start == ["0", "0"]
        assert recorder.xfer_at_start == [XFER_NEVER] * 2
        assert recorder.prof_at_start == ["1" if torch_profiler else "0"] * 2
        assert os.environ[PROF] == "0"
        assert VAR not in os.environ
        assert XFER not in os.environ
    finally:
        for sock in manager.side_kv_sockets:
            sock.close(linger=0)


# -- tp_multinode, a worker node's TP ranks -------------------------------


@pytest.mark.parametrize("torch_profiler_dir", [None, "/tmp/prof"])
def test_a_worker_nodes_tp_ranks_start_with_gtt_backed_host_memory(
    monkeypatch, torch_profiler_dir
):
    import atom.config

    monkeypatch.setenv(PROF, "0")
    store = dist.TCPStore("127.0.0.1", 0, is_master=True)
    port = store.port
    info = {
        "proc_num": 8,
        "local_proc_num": 4,
        "engine_id": "e",
        "env": {},
        "args": (
            SimpleNamespace(
                parallel_config=SimpleNamespace(),
                torch_profiler_dir=torch_profiler_dir,
            ),
        ),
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
    assert recorder.prof_at_start == ["1" if torch_profiler_dir else "0"] * 4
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
