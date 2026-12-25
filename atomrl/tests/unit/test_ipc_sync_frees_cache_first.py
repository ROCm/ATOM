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

from types import SimpleNamespace

import pytest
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
        weight_sync=SimpleNamespace(backend="auto", resolve_fp8_quantize=lambda: False),
        policy=SimpleNamespace(
            draft=SimpleNamespace(enabled=False),
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(
                    update_weights_bucket_megabytes=512, use_shm=False
                )
            ),
        ),
    )
    t._ray_rollout_mgr = SimpleNamespace(servers=[_Server(), _Server()], num_replicas=2)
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
