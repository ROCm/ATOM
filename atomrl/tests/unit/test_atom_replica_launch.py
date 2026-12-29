# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM replicas start one by one, or all at once under ATOMRL_ATOM_PARALLEL_LAUNCH=1."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from atomrl.engine.inference.atom_ray_server import ATOMReplicaManager


@pytest.fixture
def manager(monkeypatch):
    waits: list[list[str]] = []
    fake_ray = ModuleType("ray")

    def get(refs):
        waits.append(list(refs) if isinstance(refs, list) else [refs])
        return refs

    fake_ray.get = get
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    mgr = object.__new__(ATOMReplicaManager)
    mgr.servers = [
        SimpleNamespace(launch=SimpleNamespace(remote=lambda i=i: f"launch-{i}"))
        for i in range(3)
    ]
    return mgr, waits


def test_replicas_launch_one_after_another_by_default(manager, monkeypatch):
    mgr, waits = manager
    monkeypatch.delenv("ATOMRL_ATOM_PARALLEL_LAUNCH", raising=False)
    mgr._launch_servers()
    assert waits == [["launch-0"], ["launch-1"], ["launch-2"]]


def test_replicas_launch_together_when_asked(manager, monkeypatch):
    mgr, waits = manager
    monkeypatch.setenv("ATOMRL_ATOM_PARALLEL_LAUNCH", "1")
    mgr._launch_servers()
    assert waits == [["launch-0", "launch-1", "launch-2"]]


@pytest.mark.parametrize(
    "tp, disable_ar, env_ar, env_ag, expected",
    [
        (2, None, None, None, "0"),
        (4, True, "0", None, "0"),
        (2, None, None, "1", "1"),
        (2, True, None, "0", "0"),
        (2, False, "1", None, None),
        (2, None, "0", None, None),
        # Enabling custom all-reduce must not discard an explicit gather setting.
        (2, None, "0", "0", "0"),
        (2, None, "0", "1", "1"),
        (4, False, "1", "0", "0"),
        (1, None, None, "0", None),
        (1, True, None, None, None),
        (1, None, None, None, None),
    ],
)
def test_atom_replica_all_gather_env(
    monkeypatch, tp, disable_ar, env_ar, env_ag, expected
):
    name = "ATOM_USE_CUSTOM_ALL_GATHER"
    for key, value in [(name, env_ag), ("ATOMRL_DISABLE_CUSTOM_AR", env_ar)]:
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    remote = Mock()
    ray = ModuleType("ray")
    ray.remote = lambda cls: remote
    servers = [Mock(), Mock()]
    remote.options.return_value.remote.side_effect = servers
    waited = []
    ray.get = waited.append
    monkeypatch.delenv("ATOMRL_ATOM_PARALLEL_LAUNCH", raising=False)
    ray.get_runtime_context = lambda: SimpleNamespace(
        get_job_id=lambda: "job", get_node_id=lambda: "node"
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(
        sys.modules,
        "ray.util.scheduling_strategies",
        SimpleNamespace(NodeAffinitySchedulingStrategy=Mock()),
    )
    group = SimpleNamespace(
        num_workers=2 * tp,
        execute_all_sync=lambda method: [
            {"node_id": "node", "gpu_ids": [i]} for i in range(2 * tp)
        ],
    )
    kwargs = {"tensor_parallel_size": tp}
    if disable_ar is not None:
        kwargs["disable_custom_all_reduce"] = disable_ar
    mgr = ATOMReplicaManager(group, "test", kwargs)
    monkeypatch.setattr(mgr, "_get_true_vocab_size", lambda: None)
    monkeypatch.setattr(mgr, "_gdn_state_overrides", dict)
    mgr.create()

    assert remote.options.call_count == 2
    assert mgr.servers == servers
    for server in servers:
        server.launch.remote.assert_called_once_with()
    assert waited == [server.launch.remote.return_value for server in servers]
    env = remote.options.call_args.kwargs["runtime_env"]["env_vars"]
    assert env.get(name) == expected
    assert os.environ.get(name) == env_ag


@pytest.mark.parametrize("error", [OSError, ValueError, KeyError])
def test_unreadable_model_config_keeps_the_engines_own_gdn_dtype(monkeypatch, error):
    import transformers

    def broken(*args, **kwargs):
        raise error("no such config")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", broken)
    mgr = object.__new__(ATOMReplicaManager)
    mgr.model_name = "some/model"
    assert mgr._gdn_state_overrides() == {}


@pytest.mark.parametrize(
    ("model_type", "declared", "expected"),
    [
        ("qwen3_5_text", "float32", {"mamba_ssm_dtype": "float32"}),
        ("qwen3_5_moe_text", "torch.float32", {"mamba_ssm_dtype": "float32"}),
        ("qwen3_5_text", "bfloat16", {}),
        ("qwen3_5_text", None, {}),
        ("llama", "float32", {}),
    ],
)
def test_rollout_opts_into_the_trainers_gdn_state_dtype(
    monkeypatch, model_type, declared, expected
):
    import transformers

    text = SimpleNamespace(model_type=model_type, mamba_ssm_dtype=declared)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(text_config=text),
    )
    mgr = object.__new__(ATOMReplicaManager)
    mgr.model_name = "some/model"
    assert mgr._gdn_state_overrides() == expected


@pytest.mark.parametrize(
    "hosts, trainer, in_env, expected",
    [
        (["a"], "b", None, "1"),
        (["a"], "b", "0", "0"),
        (["a", "b"], "a", None, "1"),
        (["a"], "a", None, None),
        (["a", "b"], None, None, None),
    ],
)
def test_replicas_synced_over_rdma_from_another_host_keep_userptr_memory(
    monkeypatch, hosts, trainer, in_env, expected
):
    """At 0, ATOM's default for its GPU workers, RCCL cannot register their buffers with the NIC.

    ``hosts`` are the replicas', ``trainer`` that of the rank that sends the weights over RDMA,
    if one does.
    """
    name = "HSA_USERPTR_FOR_PAGED_MEM"
    monkeypatch.delenv(name, raising=False)
    if in_env is not None:
        monkeypatch.setenv(name, in_env)
    remote, ray = Mock(), ModuleType("ray")
    ray.remote, ray.get = lambda cls: remote, lambda refs: refs
    ray.get_runtime_context = lambda: SimpleNamespace(
        get_job_id=lambda: "job", get_node_id=lambda: "a"
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(
        sys.modules,
        "ray.util.scheduling_strategies",
        SimpleNamespace(NodeAffinitySchedulingStrategy=Mock()),
    )
    group = SimpleNamespace(
        num_workers=len(hosts),
        execute_all_sync=lambda method: [
            {"node_id": host, "gpu_ids": [0]} for host in hosts
        ],
    )
    sender = SimpleNamespace(
        execute_rank_zero_sync=lambda method: {"node_id": trainer, "gpu_ids": [0]}
    )
    mgr = ATOMReplicaManager(
        group, "test", {}, rdma_trainer=None if trainer is None else sender
    )
    monkeypatch.setattr(mgr, "_get_true_vocab_size", lambda: None)
    monkeypatch.setattr(mgr, "_gdn_state_overrides", dict)

    mgr.create()

    envs = [
        call.kwargs["runtime_env"]["env_vars"] for call in remote.options.call_args_list
    ]
    assert [env.get(name) for env in envs] == [expected] * len(hosts)
