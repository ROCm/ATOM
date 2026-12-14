# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 ``use_rollout_indexer_replay``, from the ATOM rollout to the training rank.

The engine is asked for the compressed rows its indexers selected and every replica
must offer them; a replica leaves each completion's rows in the Ray object store, one
object per C4 layer; the trainer carries the references with the sample, and a rank
fetches the layers it runs.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.engine.inference import (
    atom_ray_server,
    checkpoint_fp8_export,
    vllm_http_engine,
)
from atomrl.engine.inference.atom_ray_server import ATOMRayServer
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.actor_worker import AtomActorWorker

C4_LAYERS, TOP_K = 3, 4


def _trainer(on=True):
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        seed=1,
        weight_sync=SimpleNamespace(
            resolve_fp8_quantize=lambda: False,
            validate_fp8_quantization_location=lambda *a, **k: None,
        ),
        policy=SimpleNamespace(
            training=SimpleNamespace(
                megatron_cfg=SimpleNamespace(use_rollout_indexer_replay=on)
            ),
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(calculate_log_probs=False)
            ),
            max_total_sequence_length=32,
            max_response_length=16,
            max_prompt_length=0,
        ),
    )
    trainer._actor_wg = SimpleNamespace(num_workers=16)
    return trainer


# ── setup ──────────────────────────────────────────────────────────────────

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
    """Two fake ATOM replicas; set `features[i]` to what replica i offers."""
    features = [set(), set()]
    created = []

    class _Manager:
        num_replicas = 2

        def __init__(self, wg, model, engine_kwargs, **kwargs):
            self.engine_kwargs = engine_kwargs
            self.servers = [
                SimpleNamespace(
                    supports=SimpleNamespace(remote=lambda f, i=i: f in features[i])
                )
                for i in range(2)
            ]
            created.append(self)

        def create(self):
            pass

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", _Manager)
    monkeypatch.setattr(
        vllm_http_engine, "VLLMHttpEngine", lambda mgr, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        checkpoint_fp8_export, "is_fp8_block_checkpoint", lambda model: False
    )
    return features, created


def test_the_engine_is_asked_for_the_rows(replicas):
    features, created = replicas
    features[0].add("return_indexer_topk")
    features[1].add("return_indexer_topk")
    RLTrainer._setup_ray_atom_rollout(_trainer(), "model", VCFG, ATOM_CFG)
    assert created[0].engine_kwargs["enable_return_indexer_topk"] is True


def test_a_replica_that_cannot_return_the_rows_fails_setup(replicas):
    features, _ = replicas
    features[0].add("return_indexer_topk")
    with pytest.raises(
        RuntimeError, match=r"ATOM replicas \[1\] cannot return the indexer top-k"
    ):
        RLTrainer._setup_ray_atom_rollout(_trainer(), "model", VCFG, ATOM_CFG)


def test_without_the_replay_no_rows_are_asked_for(replicas):
    _, created = replicas
    RLTrainer._setup_ray_atom_rollout(_trainer(on=False), "model", VCFG, ATOM_CFG)
    assert "enable_return_indexer_topk" not in created[0].engine_kwargs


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
    # A reference of these tests is the object it stands for.
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=lambda rows: rows))
    return ATOMRayServer("model", {}, replica_rank=0)


def _serve(server, completions):
    server.engine = SimpleNamespace(
        generate=lambda prompts, params, request_ids: [
            {"text": "", "token_ids": [9, 10], **completion}
            for completion in completions
        ],
        get_metrics_statistics=dict,
    )
    prompts = [[1, 2]] * len(completions)
    return asyncio.run(server.generate_batch(prompts, {"max_tokens": 2}))


def test_the_server_stores_each_c4_layers_rows_as_an_object(server):
    selected = [
        np.arange(3 * C4_LAYERS * TOP_K, dtype=np.int32).reshape(3, C4_LAYERS, TOP_K)
        + 100 * i
        for i in range(2)
    ]

    out = _serve(server, [{"indexer_topk": rows} for rows in selected])

    for completion, rows in zip(out, selected):
        stored = completion["indexer_topk"]
        assert len(stored) == C4_LAYERS
        for layer, layer_rows in enumerate(stored):
            assert layer_rows.dtype == np.int32 and layer_rows.flags.c_contiguous
            assert np.array_equal(layer_rows, rows[:, layer])


def test_an_engine_that_returns_no_rows_stores_none(server):
    (completion,) = _serve(server, [{}])
    assert completion["indexer_topk"] is None


# ── the trainer ────────────────────────────────────────────────────────────


class _Tokenizer:
    pad_token_id = 0

    def __call__(
        self, text, add_special_tokens=False, truncation=False, max_length=None
    ):
        return {"input_ids": [1, 2, 3]}


def _rollout(results, on=True):
    trainer = _trainer(on)
    trainer._tokenizer = _Tokenizer()
    trainer._ray_use_atom = True
    trainer._ray_vllm_engine = SimpleNamespace(
        generate_tokens=lambda prompts, sp: results, is_sleeping=False
    )
    trainer._device = torch.device("cpu")
    *_, ragged = trainer._rollout_with_ray_vllm(
        ["q"] * len(results), 1, sampling_params={}
    )
    return ragged


def _completion(**fields):
    return {"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8], **fields}


def test_the_references_stay_with_their_samples():
    results = [
        _completion(indexer_topk=[f"{sample}{layer}" for layer in range(C4_LAYERS)])
        for sample in "ab"
    ]

    ragged = _rollout(results)

    assert ragged["rollout_indexer_topk"] == [["a0", "a1", "a2"], ["b0", "b1", "b2"]]


def test_a_rollout_without_the_rows_is_refused():
    with pytest.raises(RuntimeError, match="ATOM rollout returned no indexer_topk"):
        _rollout([_completion(indexer_topk=None)])


def test_without_the_replay_the_samples_carry_no_references():
    ragged = _rollout([_completion(indexer_topk=["a0"])], on=False)
    assert "rollout_indexer_topk" not in ragged


# ── the training rank ──────────────────────────────────────────────────────


def _worker(monkeypatch, layers):
    """A rank that runs the C4 ``layers`` (layer -> its place among the model's), and
    the fetches it makes."""
    fetches = []

    def get(refs):
        fetches.append(list(refs))
        return [f"rows of {ref}" for ref in refs]

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=get))
    worker = object.__new__(AtomActorWorker)
    worker._engine = SimpleNamespace(rollout_indexer_layers=lambda: layers)
    return worker, fetches


def _batch(references=None):
    ragged = {} if references is None else {"rollout_indexer_topk": references}
    return DataProto(tensors={"input_ids": torch.zeros(2, 4)}, ragged=ragged)


REFERENCES = [["a0", "a1", "a2", "a3"], ["b0", "b1", "b2", "b3"]]


def test_a_rank_fetches_the_rows_of_its_own_layers_at_once(monkeypatch):
    worker, fetches = _worker(monkeypatch, {4: 1, 6: 2})
    batch = _batch(REFERENCES)

    worker._fetch_rollout_indexer_topk(batch)

    assert fetches == [["a1", "a2", "b1", "b2"]]
    assert batch.ragged["rollout_indexer_topk"] == [
        {4: "rows of a1", 6: "rows of a2"},
        {4: "rows of b1", 6: "rows of b2"},
    ]


def test_a_rank_without_c4_layers_fetches_nothing(monkeypatch):
    worker, fetches = _worker(monkeypatch, {})
    batch = _batch(REFERENCES)

    worker._fetch_rollout_indexer_topk(batch)

    assert fetches == [[]]
    assert batch.ragged["rollout_indexer_topk"] == [{}, {}]


def test_a_batch_without_references_is_left_alone(monkeypatch):
    """The reference pass, and every pass without the replay."""
    worker, fetches = _worker(monkeypatch, {4: 1})
    batch = _batch()

    worker._fetch_rollout_indexer_topk(batch)

    assert fetches == []
    assert batch.ragged == {}


def test_samples_short_of_a_ranks_layers_are_refused(monkeypatch):
    worker, _ = _worker(monkeypatch, {4: 1, 6: 2})

    with pytest.raises(
        RuntimeError, match=r"rows \[1\] carry fewer than the 3 C4 layers"
    ):
        worker._fetch_rollout_indexer_topk(_batch([REFERENCES[0], ["b0", "b1"]]))
