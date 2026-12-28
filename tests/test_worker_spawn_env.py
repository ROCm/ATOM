# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPU environment a worker starts with (``atom.process_env.gpu_worker_env``)
and the three places that spawn GPU workers, each driven with a fake process
that records the environment at ``start()`` instead of spawning one."""

import ctypes
import logging
import multiprocessing
import os
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch.distributed as dist

from atom.config import Config
from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine import core_manager
from atom.model_engine import tp_multinode
from atom.model_engine.arg_utils import EngineArgs
from atom.process_env import gpu_worker_env, pageable_copy_env, scoped_env
from atom.utils import pci_topology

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
        self.host_backing_at_start = []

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
                recorder.host_backing_at_start.append(
                    (os.environ.get(USERPTR_VAR), os.environ.get(SVM_VAR))
                )
                assert [_c_getenv(name) for name in ROCPROF_VARS] == [None, None]

            def is_alive(self):
                return True

        return _Process()

    def Barrier(self, parties):
        return None


GTT, USERPTR = ("0", "0"), ("1", None)


@pytest.fixture
def rdma_nic(monkeypatch):
    """Sets whether this node has an RDMA NIC RCCL may use."""
    for name in ("NCCL_IB_DISABLE", "NCCL_NET"):
        monkeypatch.delenv(name, raising=False)

    def set_nic(present):
        monkeypatch.setattr(pci_topology, "has_active_rdma_device", lambda: present)

    set_nic(True)
    return set_nic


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


def test_pageable_copy_env_stages_every_pageable_copy():
    # HIP reads the threshold in MiB: 4 TiB, past any single copy.
    assert pageable_copy_env() == {XFER: XFER_NEVER}
    assert int(XFER_NEVER) << 20 == 4 << 40


def test_pageable_copy_env_keeps_the_launchers_value(monkeypatch):
    monkeypatch.setenv(XFER, "1")
    assert pageable_copy_env() == {XFER: "1"}
    assert gpu_worker_env()[XFER] == "1"


def _host_backing(**kwargs):
    env = gpu_worker_env(**kwargs)
    return env.get(USERPTR_VAR), env.get(SVM_VAR)


def test_workers_whose_rccl_may_cross_nodes_over_rdma_keep_userptr(rdma_nic):
    """GTT cannot be registered with the NIC."""
    assert _host_backing(rccl_spans_nodes=True) == USERPTR
    assert _host_backing() == GTT
    rdma_nic(False)
    assert _host_backing(rccl_spans_nodes=True) == GTT


@pytest.mark.parametrize(
    "userptr, nic, warns", [(None, True, True), ("0", True, True), (None, False, False)]
)
def test_a_group_over_nodes_left_on_gtt_is_told_what_to_set(
    monkeypatch, rdma_nic, caplog, userptr, nic, warns
):
    """Its first collective over the NIC fails, naming neither switch."""
    monkeypatch.setattr(logging.getLogger("atom"), "propagate", True)
    rdma_nic(nic)
    if userptr is not None:
        monkeypatch.setenv(USERPTR_VAR, userptr)
    keep_gtt = userptr is None
    assert _host_backing(rccl_spans_nodes=True, keep_gtt=keep_gtt) == GTT
    assert (f"Set {USERPTR_VAR}=1" in caplog.text) is warns


@pytest.mark.parametrize(
    "name, value, backing",
    [
        ("NCCL_IB_DISABLE", "1", GTT),
        ("NCCL_IB_DISABLE", "0", USERPTR),  # as RDMA launches spell it out
        ("NCCL_NET", "Socket", GTT),
        ("NCCL_NET", "IB", USERPTR),
    ],
)
def test_workers_whose_rccl_is_kept_off_the_nic_select_gtt(
    monkeypatch, rdma_nic, name, value, backing
):
    monkeypatch.setenv(name, value)
    assert _host_backing(rccl_spans_nodes=True) == backing


@pytest.mark.parametrize(
    "name, value, backing",
    [(USERPTR_VAR, "0", GTT), (SVM_VAR, "0", (None, "0")), (USERPTR_VAR, "1", USERPTR)],
)
def test_the_launchers_host_backing_wins_across_nodes(
    monkeypatch, rdma_nic, name, value, backing
):
    monkeypatch.setenv(name, value)
    assert _host_backing(rccl_spans_nodes=True) == backing


@pytest.mark.parametrize("state, active", [("4: ACTIVE", True), ("1: DOWN", False)])
def test_an_rdma_device_counts_with_an_active_port(tmp_path, state, active):
    assert not pci_topology.has_active_rdma_device(tmp_path / "none")
    port = tmp_path / "mlx5_0" / "ports" / "1"
    port.mkdir(parents=True)
    (port / "state").write_text(f"{state}\n")
    assert pci_topology.has_active_rdma_device(tmp_path) is active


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


@pytest.mark.parametrize(
    "dwdp,launcher,sdma,queues,spans,backing",
    [
        (False, {}, None, None, False, GTT),
        (True, {}, "1", "9", False, GTT),
        (True, {SDMA_VAR: "0", QUEUES_VAR: "many"}, "0", "many", False, GTT),
        (False, {}, None, None, True, USERPTR),
    ],
)
def test_model_runner_workers_start_with_the_gpu_worker_env(
    monkeypatch, rdma_nic, dwdp, launcher, sdma, queues, spans, backing
):
    """And, under DWDP, with the SDMA engine and hardware queues of its pulls,
    or the launcher's own values as they are."""
    for name in (SDMA_VAR, QUEUES_VAR):
        monkeypatch.delenv(name, raising=False)
    for name, value in launcher.items():
        monkeypatch.setenv(name, value)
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
        enable_dwdp=dwdp,
        rccl_spans_nodes=spans,
        keeps_gtt_across_nodes=False,
        parallel_config=SimpleNamespace(data_parallel_size=8),
    )
    manager = manager_cls(None, 2, "pkg.ModelRunner", config)
    try:
        assert recorder.sdma_at_start == [sdma, sdma]
        assert recorder.queues_at_start == [queues, queues]
        assert recorder.xfer_at_start == [XFER_NEVER] * 2
        assert recorder.host_backing_at_start == [backing] * 2
        for name in (SDMA_VAR, QUEUES_VAR, XFER):
            assert os.environ.get(name) == launcher.get(name)
    finally:
        for sock in manager.side_kv_sockets:
            sock.close(linger=0)


@pytest.mark.parametrize(
    "tp_spans, dp_size, dp_local, dp_rank, logical, plugin, spans",
    [
        (True, 1, 1, 0, 0, None, True),
        (False, 1, 1, 0, 0, None, False),
        (False, 8, 4, 0, 0, None, True),
        (False, 8, 4, 4, 0, None, True),
        (False, 8, 8, 3, 0, None, False),  # rank 3 of a single node's group
        # --fake-eplb on 4 GPUs: one node's 8 ranks, then its 8 of 16
        (False, 8, 4, 0, 8, None, False),
        (False, 16, 4, 0, 8, None, True),
        (False, 8, 4, 0, 0, "vllm", False),
    ],
)
def test_config_says_whether_rccl_spans_nodes(
    tp_spans, dp_size, dp_local, dp_rank, logical, plugin, spans
):
    config = SimpleNamespace(
        is_multinode_tp=tp_spans,
        dp_logical_size=logical,
        plugin_config=plugin,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_size_local=dp_local,
            data_parallel_rank=dp_rank,
        ),
    )
    assert Config.rccl_spans_nodes.fget(config) is spans


@pytest.mark.parametrize(
    "changed, keeps",
    [
        ({}, True),
        ({"gfx": "gfx950"}, False),
        ({"is_multinode_tp": False}, False),
        ({"tensor_parallel_size": 4}, False),
        ({"model_type": "qwen3"}, False),
        ({"method": "mtp"}, False),
        ({"mono": "0"}, False),
    ],
)
def test_only_the_persistent_decode_kernels_group_keeps_gtt(
    monkeypatch, changed, keeps
):
    """An eviction can hang it; every other group over nodes needs the NIC."""
    of = {
        "gfx": "gfx1250",
        "is_multinode_tp": True,
        "tensor_parallel_size": 8,
        "model_type": "deepseek_v41_text",
        "method": "dspark",
        "mono": "1",
    } | changed
    chip_info = ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = lambda: of["gfx"]
    for name in ("aiter", "aiter.jit", "aiter.jit.utils"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, chip_info.__name__, chip_info)
    monkeypatch.setenv("ATOM_MONO_ENABLE", of["mono"])
    config = SimpleNamespace(
        is_multinode_tp=of["is_multinode_tp"],
        tensor_parallel_size=of["tensor_parallel_size"],
        hf_config=SimpleNamespace(model_type=of["model_type"]),
        speculative_config=SimpleNamespace(method=of["method"]),
    )
    assert Config.keeps_gtt_across_nodes.fget(config) is keeps


# -- tp_multinode, a worker node's TP ranks -------------------------------


@pytest.mark.parametrize("keep_gtt, backing", [(False, USERPTR), (True, GTT)])
def test_a_worker_nodes_tp_ranks_start_with_the_gpu_worker_env(
    monkeypatch, rdma_nic, keep_gtt, backing
):
    import atom.config

    store = dist.TCPStore("127.0.0.1", 0, is_master=True)
    port = store.port
    info = {
        "proc_num": 8,
        "local_proc_num": 4,
        "engine_id": "e",
        "env": {},
        "args": (
            SimpleNamespace(
                parallel_config=SimpleNamespace(), keeps_gtt_across_nodes=keep_gtt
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
    assert recorder.xfer_at_start == [XFER_NEVER] * 4
    assert recorder.host_backing_at_start == [backing] * 4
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
    assert recorder.host_backing_at_start == [GTT] * 2
    # the worker's log level still reaches it beside the GPU environment
    assert recorder.log_level_at_start == ["DEBUG", "DEBUG"]
