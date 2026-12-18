# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""R3 on an ATOM rollout: the engine is asked for routes, every replica must
offer them, and they reach the trainer the way vLLM's do."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from atomrl.engine.inference import (
    atom_ray_server,
    checkpoint_fp8_export,
    vllm_http_engine,
)
from atomrl.engine.inference.atom_ray_server import ATOMRayServer
from atomrl.moe.r3_scope import assert_supported_r3
from atomrl.trainer.rl_trainer import RLTrainer

LAYERS, TOP_K = 43, 6


@pytest.mark.parametrize("backend", ["vllm", "atom", "ATOM"])
def test_r3_runs_on_either_rollout_engine(backend):
    assert_supported_r3(replay_mode="hard_assignment", generation_backend=backend)


def test_r3_refuses_other_engines_and_distribution_replay():
    with pytest.raises(RuntimeError, match="vllm or atom"):
        assert_supported_r3(replay_mode="hard_assignment", generation_backend="sglang")
    with pytest.raises(RuntimeError, match="hard_assignment"):
        assert_supported_r3(replay_mode="distribution", generation_backend="atom")


# ── setup ──────────────────────────────────────────────────────────────────


def _trainer(r3_enabled=False, rollout_replay=False):
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        seed=1,
        moe=SimpleNamespace(
            r3=SimpleNamespace(enabled=r3_enabled, rollout_replay=rollout_replay)
        ),
        weight_sync=SimpleNamespace(
            resolve_fp8_quantize=lambda: False,
            validate_fp8_quantization_location=lambda *a, **k: None,
        ),
    )
    trainer._actor_wg = SimpleNamespace(num_workers=16)
    return trainer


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
ATOM_CFG = SimpleNamespace(
    tensor_parallel_size=8, enable_prefix_caching=True, engine_kwargs={}
)


@pytest.fixture
def replicas(monkeypatch):
    """Two fake ATOM replicas of two ranks; set `features[i]` to what replica
    i's ranks report."""
    features = [set(), set()]
    created = []

    class _Manager:
        num_replicas = 2

        def __init__(self, wg, model, engine_kwargs, **kwargs):
            self.engine_kwargs = engine_kwargs
            created.append(self)

        def create(self):
            pass

        def collective_rpc(self, method):
            assert method == "get_worker_capabilities"
            return [[{"features": sorted(f)}] * 2 for f in features]

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", _Manager)
    monkeypatch.setattr(
        vllm_http_engine, "VLLMHttpEngine", lambda mgr, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        checkpoint_fp8_export, "is_fp8_block_checkpoint", lambda model: False
    )
    return features, created


@pytest.mark.parametrize("flags", [{"r3_enabled": True}, {"rollout_replay": True}])
def test_r3_asks_every_replica_for_routes(replicas, flags):
    features, created = replicas
    features[0].add("return_routed_experts")
    features[1].add("return_routed_experts")
    RLTrainer._setup_ray_atom_rollout(_trainer(**flags), "model", VCFG, ATOM_CFG)
    assert created[0].engine_kwargs["enable_return_routed_experts"] is True


def test_a_replica_that_cannot_return_routes_fails_setup(replicas):
    features, _ = replicas
    features[0].add("return_routed_experts")
    with pytest.raises(
        RuntimeError,
        match=r"cannot return routed experts .* by replica: \{1: 'not reported'\}",
    ):
        RLTrainer._setup_ray_atom_rollout(
            _trainer(r3_enabled=True), "model", VCFG, ATOM_CFG
        )


def test_without_r3_no_routes_are_asked_for(replicas):
    _, created = replicas
    RLTrainer._setup_ray_atom_rollout(_trainer(), "model", VCFG, ATOM_CFG)
    assert "enable_return_routed_experts" not in created[0].engine_kwargs


# ── the server ─────────────────────────────────────────────────────────────


@dataclass
class _SamplingParams:
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    stop_strings: list[str] | None = None
    logprobs: bool | int | None = None
    n: int = 1


@pytest.fixture
def server(monkeypatch):
    atom = ModuleType("atom")
    sampling_params = ModuleType("atom.sampling_params")
    sampling_params.SamplingParams = _SamplingParams
    atom.sampling_params = sampling_params
    monkeypatch.setitem(sys.modules, "atom", atom)
    monkeypatch.setitem(sys.modules, "atom.sampling_params", sampling_params)
    return ATOMRayServer("model", {}, replica_rank=0)


def test_the_server_hands_back_each_completions_routes(server):
    routes = [np.full((3, LAYERS, TOP_K), i, dtype=np.uint8) for i in range(2)]
    server.engine = SimpleNamespace(
        generate=lambda prompts, params, request_ids: [
            {"text": "", "token_ids": [9, 10], "routed_experts": r} for r in routes
        ],
        get_metrics_statistics=dict,
    )
    out = asyncio.run(server.generate_batch([[1, 2], [1, 2]], {"max_tokens": 2}))
    assert [o["routed_experts"] is r for o, r in zip(out, routes)] == [True, True]


# ── the trainer ────────────────────────────────────────────────────────────


def _rollout_trainer(results, log_probs=False):
    trainer = _trainer(r3_enabled=True)
    trainer.config.policy = SimpleNamespace(
        generation=SimpleNamespace(
            vllm_cfg=SimpleNamespace(calculate_log_probs=log_probs)
        ),
        max_total_sequence_length=32,
        max_prompt_length=0,
        max_response_length=16,
    )
    trainer._tokenizer = _Tokenizer()
    trainer._ray_use_atom = True
    trainer._ray_vllm_engine = SimpleNamespace(
        generate_tokens=lambda prompts, sp: results, is_sleeping=False
    )
    trainer._device = torch.device("cpu")
    return trainer


class _Tokenizer:
    pad_token_id = 0

    def __call__(
        self, text, add_special_tokens=False, truncation=False, max_length=None
    ):
        return {"input_ids": [1, 2, 3]}


def test_atom_routes_reach_the_trainer_as_int16_per_completion():
    routes = np.arange(4 * LAYERS * TOP_K, dtype=np.uint8).reshape(4, LAYERS, TOP_K)
    results = [
        {"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8], "routed_experts": routes}
    ]
    trainer = _rollout_trainer(results)
    *_, ragged = trainer._rollout_with_ray_vllm(["q"], 1, sampling_params={})
    (got,) = ragged["rollout_routing"]
    assert got.dtype == torch.int16
    assert torch.equal(got, torch.as_tensor(routes, dtype=torch.int16))


def test_missing_atom_routes_name_the_engine():
    results = [
        {"prompt_token_ids": [1, 2, 3], "token_ids": [7], "routed_experts": None}
    ]
    with pytest.raises(RuntimeError, match="ATOM rollout returned no routed_experts"):
        _rollout_trainer(results)._rollout_with_ray_vllm(["q"], 1, sampling_params={})


def test_atom_routes_of_the_wrong_length_are_refused():
    short = np.zeros((2, LAYERS, TOP_K), dtype=np.uint8)
    results = [
        {"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8], "routed_experts": short}
    ]
    with pytest.raises(
        ValueError, match=r"ATOM routed_experts shape mismatch: expected \[4"
    ):
        _rollout_trainer(results)._rollout_with_ray_vllm(["q"], 1, sampling_params={})


def test_rollout_log_probs_land_after_the_prompt():
    routes = np.zeros((4, LAYERS, TOP_K), dtype=np.uint8)
    results = [
        {
            "prompt_token_ids": [1, 2, 3],
            "token_ids": [7, 8],
            "routed_experts": routes,
            "logprobs": [-0.5, -1.5],
        },
    ]
    _, _, _, lps, _ = _rollout_trainer(results, log_probs=True)._rollout_with_ray_vllm(
        ["q"], 1, sampling_params={"logprobs": 0}
    )
    assert lps.tolist() == [[0.0, 0.0, -0.5, -1.5]]


@pytest.mark.parametrize(
    ("logprobs", "match"),
    [(None, "returned no log-probs"), ([-0.5], "returned 1 log-probs")],
)
def test_missing_rollout_log_probs_are_refused_not_zeroed(logprobs, match):
    """Zeros would read as probability 1 in TIS and in the rollout/trainer comparison."""
    routes = np.zeros((4, LAYERS, TOP_K), dtype=np.uint8)
    results = [
        {
            "prompt_token_ids": [1, 2, 3],
            "token_ids": [7, 8],
            "routed_experts": routes,
            "logprobs": logprobs,
        },
    ]
    with pytest.raises(
        RuntimeError, match=f"ATOM rollout {match} for 2 response tokens"
    ):
        _rollout_trainer(results, log_probs=True)._rollout_with_ray_vllm(
            ["q"], 1, sampling_params={"logprobs": 0}
        )


def test_requests_without_logprobs_do_not_expect_them():
    """Validation passes its own sampling params without "logprobs"; the rollout returns none."""
    routes = np.zeros((4, LAYERS, TOP_K), dtype=np.uint8)
    results = [
        {"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8], "routed_experts": routes}
    ]
    _, _, _, lps, _ = _rollout_trainer(results, log_probs=True)._rollout_with_ray_vllm(
        ["q"], 1, sampling_params={"temperature": 1.0, "top_p": 0.7}
    )
    assert lps is None
