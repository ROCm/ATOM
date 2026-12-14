# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Lumen DSV4 FP8 actor on an ATOM rollout: the rollout runs in the FP8 formats
the actor's fake quant follows, and setup fails when it would not."""

from __future__ import annotations

import asyncio
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
from atomrl.engine.inference import (
    atom_ray_server,
    checkpoint_fp8_export,
    vllm_http_engine,
)
from atomrl.engine.inference.atom_ray_server import (
    DSV4_ATOM_FORMATS,
    ATOMRayServer,
    ATOMReplicaManager,
)
from atomrl.trainer.rl_trainer import RLTrainer

E8M0_ENV = "ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE"


def _trainer(training_backend, fp8="e4m3"):
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        seed=1,
        policy=SimpleNamespace(training_backend=training_backend),
        quantization=SimpleNamespace(training=SimpleNamespace(fp8=fp8)),
        moe=SimpleNamespace(r3=SimpleNamespace(enabled=False, rollout_replay=False)),
        weight_sync=SimpleNamespace(
            resolve_fp8_quantize=lambda: False,
            validate_fp8_quantization_location=lambda *a, **k: None,
        ),
    )
    trainer._actor_wg = SimpleNamespace(num_workers=16)
    return trainer


def _atom_cfg(kv_cache_dtype="auto", **engine_kwargs):
    return SimpleNamespace(
        tensor_parallel_size=8,
        kv_cache_dtype=kv_cache_dtype,
        engine_kwargs=engine_kwargs,
    )


VCFG = SimpleNamespace(
    seed=None,
    max_model_len=None,
    quantization="",
    use_shm=False,
    gpu_memory_utilization=0.5,
    max_num_batched_tokens=8192,
    max_num_seqs=256,
    enforce_eager=False,
    trust_remote_code=True,
    enable_chunked_prefill=True,
    sleep_level=2,
    enable_sleep_mode=True,
)


@pytest.fixture
def replicas(monkeypatch):
    """Two fake ATOM replicas; `formats[i]` is what replica i reports."""
    formats = [dict(DSV4_ATOM_FORMATS), dict(DSV4_ATOM_FORMATS)]
    created = []

    class _Manager:
        num_replicas = 2

        def __init__(self, wg, model, engine_kwargs, *, env_vars=None, **kwargs):
            self.engine_kwargs = engine_kwargs
            self.env_vars = env_vars
            self.servers = [
                SimpleNamespace(
                    rollout_formats=SimpleNamespace(remote=lambda i=i: formats[i])
                )
                for i in range(2)
            ]
            created.append(self)

        def create(self):
            pass

    monkeypatch.delenv(E8M0_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", _Manager)
    monkeypatch.setattr(
        vllm_http_engine, "VLLMHttpEngine", lambda mgr, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        checkpoint_fp8_export, "is_fp8_block_checkpoint", lambda model: False
    )
    return formats, created


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_a_lumen_dsv4_fp8_actor_gets_atom_in_its_formats(replicas, kv_cache_dtype):
    _, created = replicas
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_lumen_dsv4"), "model", VCFG, _atom_cfg(kv_cache_dtype)
    )
    assert created[0].engine_kwargs["kv_cache_dtype"] == "fp8"
    assert created[0].engine_kwargs["index_cache_dtype"] == "fp8"
    assert created[0].env_vars == {E8M0_ENV: "0"}


@pytest.mark.parametrize(
    ("training_backend", "fp8"),
    [("megatron_native", "e4m3"), ("megatron_lumen_dsv4", None)],
)
def test_other_actors_keep_atoms_defaults(replicas, training_backend, fp8):
    _, created = replicas
    RLTrainer._setup_ray_atom_rollout(
        _trainer(training_backend, fp8), "model", VCFG, _atom_cfg()
    )
    assert "kv_cache_dtype" not in created[0].engine_kwargs
    assert "index_cache_dtype" not in created[0].engine_kwargs
    assert created[0].env_vars == {}


@pytest.mark.parametrize(
    ("atom_cfg", "env", "got"),
    [
        (_atom_cfg("bf16"), None, "'kv_cache_dtype': 'bf16'"),
        (_atom_cfg(index_cache_dtype="fp4"), None, "'index_cache_dtype': 'fp4'"),
        (_atom_cfg(), "1", f"'{E8M0_ENV}': '1'"),
    ],
)
def test_other_formats_for_a_lumen_dsv4_fp8_actor_are_refused(
    replicas, monkeypatch, atom_cfg, env, got
):
    _, created = replicas
    if env is not None:
        monkeypatch.setenv(E8M0_ENV, env)
    with pytest.raises(ValueError, match=re.escape(got)):
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_lumen_dsv4"), "model", VCFG, atom_cfg
        )
    assert created == []


def test_a_replica_in_other_formats_fails_setup(replicas):
    formats, _ = replicas
    formats[1]["blockscale_e8m0_scale"] = True
    with pytest.raises(RuntimeError, match=r"ATOM replicas run in \{1: "):
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_lumen_dsv4"), "model", VCFG, _atom_cfg()
        )


def test_the_server_reports_what_its_engine_resolved():
    server = ATOMRayServer("model", {}, replica_rank=0)
    server.engine = SimpleNamespace(
        config=SimpleNamespace(
            kv_cache_dtype="fp8",
            index_cache_dtype="fp4",
            quant_config=SimpleNamespace(blockscale_e8m0_scale=True),
        )
    )
    assert asyncio.run(server.rollout_formats()) == {
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "fp4",
        "blockscale_e8m0_scale": True,
    }
    # An ATOM without the scale-format switch reports no format, which fails setup.
    server.engine.config.quant_config = SimpleNamespace()
    assert asyncio.run(server.rollout_formats())["blockscale_e8m0_scale"] is None


def test_the_manager_sets_its_env_vars_over_forwarded_ones(monkeypatch):
    envs = []

    class _ServerClass:
        def options(self, **options):
            envs.append(options["runtime_env"]["env_vars"])
            server = SimpleNamespace(launch=SimpleNamespace(remote=lambda: True))
            return SimpleNamespace(remote=lambda **kwargs: server)

    ray = ModuleType("ray")
    ray.get_runtime_context = lambda: SimpleNamespace(
        get_job_id=lambda: "job", get_node_id=lambda: "node"
    )
    ray.remote = lambda cls: _ServerClass()
    ray.get = lambda ref: ref
    util = ModuleType("ray.util")
    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.NodeAffinitySchedulingStrategy = lambda **kwargs: kwargs
    ray.util, util.scheduling_strategies = util, strategies
    for name, module in (
        ("ray", ray),
        ("ray.util", util),
        ("ray.util.scheduling_strategies", strategies),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("ATOM_LOG_LEVEL", "INFO")
    monkeypatch.setenv(E8M0_ENV, "1")

    wg = SimpleNamespace(
        num_workers=1,
        execute_all_sync=lambda name: [{"node_id": "node", "gpu_ids": [3]}],
    )
    mgr = ATOMReplicaManager(
        wg,
        "model",
        {"tensor_parallel_size": 1},
        env_vars={"ATOM_LOG_LEVEL": "DEBUG", E8M0_ENV: "0"},
    )
    monkeypatch.setattr(mgr, "_get_true_vocab_size", lambda: None)
    mgr.create()

    (env,) = envs
    assert env["ATOM_LOG_LEVEL"] == "DEBUG"
    assert env[E8M0_ENV] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
