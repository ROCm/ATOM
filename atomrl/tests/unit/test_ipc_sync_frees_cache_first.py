# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The IPC weight sync returns the actors' cached memory before the receivers start.

The colocated vLLM workers begin allocating their online-FP8 reload buffers as
soon as update_weights_from_ipc starts, so an actor that empties its cache only
once its send begins is too late: with a training-peak cache (~137 GB) the device
reached 204 of 206 GB at a sync. The send itself no longer frees anything.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
from atomrl.core.config import WeightSyncConfig
from atomrl.trainer import rl_trainer
from atomrl.trainer.rl_trainer import RLTrainer


class _Stop(Exception):
    pass


def test_actor_cache_is_freed_before_receivers_start(monkeypatch) -> None:
    events: list[str] = []

    class _Remote:
        def remote(self, *a, **k):
            events.append("recv")
            return object()

    class _Server:
        update_weights_from_ipc = _Remote()

    class _ActorWG:
        num_workers = 2

        def execute_all_sync(self, name, *a, **k):
            events.append(name)
            return [{}, {}]

        def execute_all_async(self, name, *a, **k):
            events.append(name)
            raise _Stop

    t = object.__new__(RLTrainer)
    t.config = SimpleNamespace(
        weight_sync=WeightSyncConfig(),
        policy=SimpleNamespace(
            draft=SimpleNamespace(enabled=False),
            training_backend="fsdp2",
            training=SimpleNamespace(megatron_cfg=SimpleNamespace()),
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(
                    update_weights_bucket_megabytes=512, use_shm=False
                )
            ),
        ),
    )
    t._ray_use_atom = False
    t._ray_use_vllm = True
    t._ray_rollout_mgr = SimpleNamespace(
        servers=[_Server(), _Server()], num_replicas=2, tensor_parallel_size=1
    )
    t._actor_wg = _ActorWG()
    t._rollout_wg = None
    t._ray_vllm_engine = SimpleNamespace(enable_sleep=False)
    t.global_step = 0
    t._rollout_weight_version = 0
    t._pending_rollout_weight_version = None
    t._joint_resume_refit_required = False
    monkeypatch.setattr(
        RLTrainer, "_ipc_endpoints_match_actors", lambda self, mgr: True
    )

    with pytest.raises(_Stop):
        t._sync_weights_ipc()
    assert events[0] == "free_cached_memory"
    assert events.index("free_cached_memory") < events.index("recv")


_EXPORT = ["export_state_dict_safetensors"]
_RELOAD = ["wake:weights", "reload", "wake:kv_cache"]
_FREE = "free_cached_memory"
_ALL = "free_cached_memory+caches"
_WAKE_CASES = [
    ("ipc", False, True, [_ALL, "wake:weights", "recv"]),
    ("ipc", False, False, [_FREE, "wake:weights", "recv"]),
    ("rdma", False, True, [_ALL, "wake:weights", "recv"]),
    ("rdma", False, False, ["wake:weights", "recv"]),
    ("rdma", True, True, ["wake:weights", "recv"]),
    ("shared_folder", False, True, _EXPORT + [_ALL] + _RELOAD),
    ("shared_folder", False, False, _EXPORT + _RELOAD),
    ("shared_folder", True, True, _EXPORT + _RELOAD),
    ("fallback", False, True, _EXPORT + [_ALL] + _RELOAD),
    ("fallback", False, False, _EXPORT + _RELOAD),
    (
        "fallback",
        True,
        True,
        _EXPORT + ["wake:weights", "reload_http", "wake:kv_cache"],
    ),
    ("to_atom", False, True, ["get_state_dict", _ALL, "set_weight_path"]),
    ("to_atom", False, False, ["get_state_dict", "set_weight_path"]),
    ("to_atom", True, True, ["get_state_dict", "set_weight_path"]),
]


@pytest.mark.parametrize(
    ("path", "separated", "release", "expected"),
    _WAKE_CASES,
    ids=[
        f"{p}-{'separated' if s else 'colocated'}-{'release' if r else 'default'}"
        for p, s, r, _ in _WAKE_CASES
    ],
)
def test_every_sync_releases_actor_memory_once_before_a_colocated_rollout_wakes(
    monkeypatch, tmp_path, path, separated, release, expected
) -> None:
    """With release_grads_between_updates (megatron_native), each sync path
    releases the actors' cache, rotary tables and FP8 weight copies once, just
    before a rollout on their GPUs wakes or takes the weights; a rollout on its
    own workers wakes into its own memory, so nothing is released for it.
    Without the option only the CUDA IPC sync empties the allocator cache, as
    before, and nothing drops the engines' runtime caches."""
    from atomrl.core.config import AtomRLConfig

    events: list[str] = []

    class _Remote:
        def remote(self, *a, **k):
            events.append("recv")
            raise _Stop

    class _Server:
        update_weights_from_ipc = _Remote()

    class _Manager:
        # One TP=1 replica has no IPC peer for the second actor, so it falls back.
        num_replicas = 1 if path == "fallback" else 2
        tensor_parallel_size = 1
        servers = (_Server(), _Server())
        rdma_group_name = "weights"

        def start_receive_weights_rdma(self, **k):
            events.append("recv")
            raise _Stop

        def reload_weights_from_path(self, sync_dir):
            events.append("reload")

        def reload_weights_from_http(self, url, sync_dir):
            events.append("reload_http")

    class _Rollout:
        enable_sleep = True

        def wake(self, tags):
            events.append("wake:" + ",".join(tags))

    class _ActorWG:
        num_workers = 2

        def execute_all_sync(self, name, *a, **k):
            events.append(name + ("+caches" if k.get("release_runtime_caches") else ""))
            if name == "export_state_dict_safetensors":
                return [{"num_params": 1, "total_bytes": 4, "weight_url": "http://a"}]
            if name == "get_state_dict":
                return [{"w": torch.zeros(1)}]
            return [{}, {}]

    class _Atom:
        is_sleeping = True

        def set_weight_path(self, sync_dir):
            events.append("set_weight_path")
            raise _Stop

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    cfg.policy.training.megatron_cfg.release_grads_between_updates = release
    cfg.weight_sync.backend = path if path in ("rdma", "shared_folder") else "auto"
    cfg.weight_sync.shared_folder = str(tmp_path / "shared")
    monkeypatch.setenv("ATOMRL_WEIGHT_SYNC_DIR", str(tmp_path / "shm"))
    monkeypatch.setattr(rl_trainer, "_hf_metadata_dir", lambda *a: tmp_path)
    t = object.__new__(RLTrainer)
    t.config = cfg
    t._actor_wg = _ActorWG()
    t._rollout_wg = object() if separated else None
    t._ray_rollout_mgr = _Manager()
    t._ray_vllm_engine = _Rollout()
    t._ray_use_vllm = False
    t._ray_use_atom = False
    t.global_step = 0
    t._atom_engine = _Atom()
    t._vllm_persistent = False
    t._rank = 0
    t._is_distributed = False
    t._use_ray_controller = True
    t._rollout_weight_version = 0
    t._pending_rollout_weight_version = None
    t._joint_resume_refit_required = False

    sync = t._sync_weights_to_atom if path == "to_atom" else t._sync_weights_ipc
    with contextlib.suppress(_Stop):
        sync()
    assert events == expected
