# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace

import pytest
from atomrl.core.config import AtomRLConfig, MegatronConfig
from atomrl.transfer import weight_sync_bridge


def _config(quantization):
    vllm_cfg = SimpleNamespace(quantization=quantization)
    return SimpleNamespace(
        policy=SimpleNamespace(generation=SimpleNamespace(vllm_cfg=vllm_cfg))
    )


def test_rollout_prepare_is_empty_without_online_fp8(monkeypatch):
    monkeypatch.delenv("ATOMRL_FP8_PER_BLOCK", raising=False)

    assert weight_sync_bridge.rollout_prepare_from_config(_config(None)) == ()
    assert weight_sync_bridge.rollout_prepare_from_config(_config("fp8")) == ()


def test_rollout_prepare_patches_the_probe_for_fp8_per_block(monkeypatch):
    monkeypatch.delenv("ATOMRL_FP8_PER_BLOCK", raising=False)

    hooks = weight_sync_bridge.rollout_prepare_from_config(_config("fp8_per_block"))

    assert len(hooks) == 1
    module, _, name = hooks[0].partition(":")
    assert callable(getattr(importlib.import_module(module), name))


def test_rollout_prepare_follows_the_env_switch(monkeypatch):
    monkeypatch.setenv("ATOMRL_FP8_PER_BLOCK", "1")

    assert weight_sync_bridge.rollout_prepare_from_config(_config(None))


def test_ray_runtime_env_preloads_mori():
    assert weight_sync_bridge.ray_runtime_env() == {
        "worker_process_setup_hook": "mori.pull.exec.preload.mori"
    }


def test_megatron_engine_config_uses_the_adapter_key_names():
    cfg = AtomRLConfig()
    cfg.seed = 7
    cfg.policy.training.megatron_cfg = MegatronConfig(
        tensor_model_parallel_size=2, expert_model_parallel_size=4
    )

    ec = weight_sync_bridge.megatron_engine_config_from_config(cfg)

    assert ec["tensor_model_parallel_size"] == 2
    assert ec["expert_model_parallel_size"] == 4
    assert ec["pipeline_model_parallel_size"] == 1
    assert ec["data_parallel"] == "ddp"
    assert ec["seed"] == 7
    assert None not in ec.values()


class _Remote:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        async def call():
            return self._fn(*args, **kwargs)

        return call()


def test_dispatcher_routes_to_weight_sync_call():
    calls = []

    class WorkerGroup:
        def execute_all_async(self, method, fn, kw):
            calls.append(("trainer", method, fn, kw))
            return [_Remote(lambda r=r: r).remote() for r in (0, 1)]

    def server(i):
        def rpc(method, kwargs):
            calls.append(("rollout", method, kwargs))
            return i

        return SimpleNamespace(collective_rpc=_Remote(rpc))

    d = weight_sync_bridge.AtomRLDispatcher(WorkerGroup(), [server(0), server(1)])

    assert asyncio.run(d.trainers("node", a=1)) == [0, 1]
    assert asyncio.run(d.rollouts("receive", [{"v": 0}, {"v": 1}])) == [0, 1]
    assert calls[0] == ("trainer", "weight_sync_call", "node", {"a": 1})
    assert calls[1:] == [
        ("rollout", "weight_sync_call", {"fn": "receive", "kw": {"v": 0}}),
        ("rollout", "weight_sync_call", {"fn": "receive", "kw": {"v": 1}}),
    ]


def test_dispatcher_waits_for_every_replica_before_raising():
    done = []

    async def fail():
        raise RuntimeError("replica 0")

    async def finish():
        await asyncio.sleep(0.01)
        done.append(1)
        return 1

    with pytest.raises(RuntimeError, match="replica 0"):
        asyncio.run(weight_sync_bridge._gather([fail(), finish()]))
    assert done == [1]


def test_the_weight_sync_symbols_atomrl_imports_exist():
    pytest.importorskip("mori.pull")
    importlib.import_module("mori.pull.exec.preload")
    for module, name in (
        ("atomrl.weight_sync.adapters.rollouts.vllm.worker", "VllmWeightSyncMixin"),
        ("atomrl.weight_sync.adapters.trainers.megatron.adapter", "MegatronChunksSide"),
        ("atomrl.weight_sync.runtime", "trainer_call"),
        ("atomrl.weight_sync.session", "Session"),
        ("atomrl.weight_sync.session", "resolve_plan"),
    ):
        assert hasattr(importlib.import_module(module), name), (module, name)


def test_config_accepts_the_mori_pull_backend():
    cfg = AtomRLConfig()
    assert cfg.weight_sync.mori_pull.plan == "auto"
    assert cfg.policy.generation.vllm_cfg.enable_expert_parallel is False
