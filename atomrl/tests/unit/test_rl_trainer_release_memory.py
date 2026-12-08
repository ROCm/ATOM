# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How long the colocated weight sync waits for the driver to clear the actors' release."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from atomrl.trainer.rl_trainer import RLTrainer

GiB = 1 << 30


def _stub(model_dir, use_atom=True, tp=2, bucket_mb=2048, calls=None):
    calls = calls if calls is not None else []

    def execute_all_sync(method, **kwargs):
        calls.append((method, kwargs))
        return [{"reserved_before_bytes": 0.0, "reserved_after_bytes": 0.0}]

    stub = SimpleNamespace(
        _ray_use_atom=use_atom,
        _actor_wg=SimpleNamespace(execute_all_sync=execute_all_sync),
        config=SimpleNamespace(
            policy=SimpleNamespace(
                model_name=str(model_dir),
                generation=SimpleNamespace(
                    atom_cfg=SimpleNamespace(tensor_parallel_size=tp),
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
        1.25 * 32 * GiB + 2 * 2048 * (1 << 20) + 8 * GiB
    )


def test_vllm_waits_for_the_whole_release(tmp_path):
    # vLLM on ROCm keeps its weights resident and wakes its KV cache instead,
    # which needs everything the actors released.
    stub, _ = _stub(_checkpoint(tmp_path, 64 * GiB), use_atom=False)

    assert RLTrainer._atom_weight_wake_bytes(stub) is None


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
