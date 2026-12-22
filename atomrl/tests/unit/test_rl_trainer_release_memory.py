# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How long the colocated weight sync waits for the driver to clear the actors' release."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from atomrl.trainer import rl_trainer
from atomrl.trainer.rl_trainer import RLTrainer

GiB = 1 << 30


def _stub(model_dir, use_atom=True, tp=2, bucket_mb=2048, calls=None):
    calls = calls if calls is not None else []

    def execute_all_sync(method, **kwargs):
        if method == "atom_export_size":
            return [512 << 20]
        calls.append((method, kwargs))
        return [{"reserved_before_bytes": 0.0, "reserved_after_bytes": 0.0}]

    stub = SimpleNamespace(
        _ray_use_atom=use_atom,
        _ray_rollout_mgr=SimpleNamespace(tensor_parallel_size=tp),
        _actor_wg=SimpleNamespace(execute_all_sync=execute_all_sync),
        config=SimpleNamespace(
            policy=SimpleNamespace(
                model_name=str(model_dir),
                generation=SimpleNamespace(
                    vllm_cfg=SimpleNamespace(update_weights_bucket_megabytes=bucket_mb),
                ),
            )
        ),
    )
    stub._atom_weight_wake_bytes = lambda: RLTrainer._atom_weight_wake_bytes(stub)
    return stub, calls


def _checkpoint(tmp_path, total_size):
    index = {"metadata": {"total_size": total_size}, "weight_map": {}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return tmp_path


def test_atom_weight_wake_size_comes_from_the_checkpoint(tmp_path):
    # Qwen3-32B in BF16 is ~64 GiB; ATOM TP2 holds half of it on each GPU.
    stub, _ = _stub(_checkpoint(tmp_path, 64 * GiB))

    assert RLTrainer._atom_weight_wake_bytes(stub) == pytest.approx(
        1.25 * 32 * GiB + 3 * 2048 * (1 << 20) + 8 * GiB
    )


@pytest.mark.parametrize("tp", [1, 2])
def test_atom_wake_reserves_oversized_export_and_rounded_repacking(tmp_path, tp):
    stub, _ = _stub(_checkpoint(tmp_path, 64 * GiB), tp=tp)
    capacity = 3 * GiB + 1
    stub._actor_wg.execute_all_sync = lambda method: [capacity, GiB]
    expected = 1.25 * 64 * GiB / tp + 8 * GiB + capacity
    expected += (1 if tp == 1 else 2) * (3 * GiB + (1 << 20))
    assert RLTrainer._atom_weight_wake_bytes(stub) == expected


def test_atom_unknown_export_size_waits_for_full_release(tmp_path, caplog):
    stub, _ = _stub(_checkpoint(tmp_path, 64 * GiB))
    stub._actor_wg.execute_all_sync = lambda method: [None]
    with caplog.at_level(logging.WARNING, logger=rl_trainer.__name__):
        assert RLTrainer._atom_weight_wake_bytes(stub) is None
        assert RLTrainer._atom_weight_wake_bytes(stub) is None
    # Memoized, so the fallback is said once per trainer.
    assert caplog.text.count("ATOM weight-wake budget unknown") == 1


@pytest.mark.parametrize("keep_fp32", [False, True])
def test_atom_export_size_uses_worker_wire_precision(tmp_path, monkeypatch, keep_fp32):
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
    from atomrl.workers.actor_worker import AtomActorWorker

    monkeypatch.setenv("ATOMRL_SYNC_FP32", "1" if keep_fp32 else "0")
    worker = object.__new__(AtomActorWorker)
    worker._engine = object.__new__(MegatronBaseEngine)
    stub, _ = _stub(_checkpoint(tmp_path, 64 * GiB), bucket_mb=1)

    def invoke(method):
        return [getattr(worker, method)()]

    stub._actor_wg.execute_all_sync = invoke
    assert RLTrainer._atom_weight_wake_bytes(stub) is None
    del stub._atom_wake_bytes
    worker._engine._export_sizes = (1 << 20, 512)
    capacity = (4 if keep_fp32 else 2) << 20
    assert RLTrainer._atom_weight_wake_bytes(stub) == 48 * GiB + 3 * capacity


def test_vllm_has_no_atom_weight_wake_budget(tmp_path):
    stub, _ = _stub(_checkpoint(tmp_path, 64 * GiB), use_atom=False)

    assert RLTrainer._atom_weight_wake_bytes(stub) is None


def test_vllm_release_does_not_wait_for_the_driver(tmp_path):
    # vLLM ran its weight sync without these waits; only ATOM's wakes need them.
    stub, calls = _stub(_checkpoint(tmp_path, 64 * GiB), use_atom=False)

    RLTrainer._release_actor_cached_memory(stub, before="weights")
    RLTrainer._release_actor_cached_memory(stub, before="kv_cache")
    RLTrainer._release_actor_cached_memory(stub, release_runtime_caches=True)

    assert calls == [
        ("free_cached_memory", {"wait": False}),
        ("free_cached_memory", {"wait": False}),
        ("free_cached_memory", {"wait": False, "release_runtime_caches": True}),
    ]


def test_release_before_each_wake_asks_the_actors_for_the_right_wait(tmp_path):
    stub, calls = _stub(_checkpoint(tmp_path, 64 * GiB))

    RLTrainer._release_actor_cached_memory(stub, before="weights")
    RLTrainer._release_actor_cached_memory(stub, before="kv_cache")
    RLTrainer._release_actor_cached_memory(stub)

    assert calls == [
        ("free_cached_memory", {"need_free_bytes": stub._atom_weight_wake_bytes()}),
        ("free_cached_memory", {"drain": True}),
        ("free_cached_memory", {}),
    ]
