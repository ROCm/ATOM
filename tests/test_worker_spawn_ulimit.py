# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The open-file soft limit rank processes start with. Whatever starts them
raises it first, so that every rank inherits the raised limit (the API server
does the same at its start): an offline LLMEngine, a worker node's TP ranks
and the diffusion workers. No process is started here: the config step stops
the engine's constructor once the limit has been read, and the two others are
driven with a fake process that notes the limit at ``start()``."""

import pickle
import resource
from types import SimpleNamespace

import pytest
import torch.distributed as dist
from aiter_stub import stubbed_aiter

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine import core_manager
from atom.model_engine import llm_engine, tp_multinode
from atom.model_engine.arg_utils import EngineArgs


class _Stop(Exception):
    pass


class _Recorder:
    """A multiprocessing context whose processes only note the soft open-file
    limit as ``start()`` is called."""

    def __init__(self):
        self.soft_limit_at_start = []

    def Process(self, *args, **kwargs):
        recorder = self

        class _Process:
            def start(self):
                soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
                recorder.soft_limit_at_start.append(soft)

        return _Process()


@pytest.fixture
def raised_limit():
    """Lowers the soft open-file limit to 1024 for the test and yields the
    limit ``set_ulimit()`` raises it to from there."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    low = 1024 if hard == resource.RLIM_INFINITY else min(1024, hard)
    raised = 65535 if hard == resource.RLIM_INFINITY else min(65535, hard)
    if raised <= low:
        pytest.skip("the hard open-file limit leaves no room to raise the soft one")
    resource.setrlimit(resource.RLIMIT_NOFILE, (low, hard))
    try:
        yield raised
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_llm_engine_raises_soft_nofile_before_config(monkeypatch, raised_limit):
    seen = []

    def prepare_config(model, tokenizer=None, **kwargs):
        seen.append(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
        raise _Stop

    monkeypatch.setattr(llm_engine, "prepare_config", prepare_config)
    with pytest.raises(_Stop):
        llm_engine.LLMEngine("no-model")
    assert seen == [raised_limit]


def test_a_worker_nodes_tp_ranks_start_at_the_raised_soft_nofile(
    monkeypatch, raised_limit
):
    """create_engine on a worker node builds no LLMEngine: it serves its TP
    ranks and exits with their status."""
    import atom.config

    store = dist.TCPStore("127.0.0.1", 0, is_master=True)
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
        data_parallel_base_port=store.port,
    )
    with stubbed_aiter(), pytest.raises(SystemExit) as stopped:
        args.create_engine()
    assert stopped.value.code == 0
    assert recorder.soft_limit_at_start == [raised_limit] * 4


def test_diffusion_workers_start_at_the_raised_soft_nofile(monkeypatch, raised_limit):
    recorder = _Recorder()
    monkeypatch.setattr(core_manager.mp, "get_context", lambda method: recorder)
    config = DiffusionConfig(
        model_path="<test>",
        pipeline_class="tests.diffusion.test_framework._Pipeline",
        num_gpus=2,
        ulysses_degree=2,
        num_inference_steps=3,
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
    assert recorder.soft_limit_at_start == [raised_limit] * 2
