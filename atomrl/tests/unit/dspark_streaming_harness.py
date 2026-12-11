# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run the streaming disaggregated DSpark trainer on one CPU.

Three things the recipe needs cannot exist in a unit test: Ray teacher actors,
a Mooncake store and an ATOM engine. This module replaces exactly those with
in-process stand-ins. Everything else is the real code: the trainer, the DSpark
draft, the optimizer and scheduler, the Kimi K3 data path, and
``AtomTeacherRayActor`` itself, which runs here on top of a stand-in engine so
the manifest the trainer consumes is the one the actor really produces.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import torch
import transformers
from atomrl.core.config import AtomRLConfig
from atomrl.engine.inference.atom_ray_server import AtomTeacherRayActor
from atomrl.models import dspark
from atomrl.trainer.spec_distill_trainer import SpecDistillTrainer
from atomrl.transfer import eagle_mooncake_store

from tests.unit.kimi_k3_stub import KimiK3StubTokenizer
from tests.unit.optimizer_manager_loader import install_optimizer_manager

HIDDEN = 32
AUX_LAYERS = 2
VOCAB = 512
MASK_TOKEN_ID = VOCAB - 1
ACTOR_PREFIX = "kimi-k3-sddd-teacher"
TEACHER_REPLICAS = 2


class StubTokenizer(KimiK3StubTokenizer):
    """The K3 stub plus what the trainer asks of a tokenizer.

    The pad token is the end-of-message marker, which occurs inside every
    rendered conversation -- the case an ``ids != pad_id`` attention mask gets
    wrong.
    """

    pad_token = None
    eos_token = "<|end_of_msg|>"
    padding_side = "right"
    name_or_path = "stub-tokenizer"

    @property
    def pad_token_id(self):
        return self.convert_tokens_to_ids(self.pad_token)


class GetTimeoutError(TimeoutError):
    """Stands in for ``ray.exceptions.GetTimeoutError``, also a ``TimeoutError``."""


class _NoReply(RuntimeError):
    """A stand-in teacher raises this for a call that would never return."""


class _Ref:
    """What ``.remote()`` returns: a result, or the error ``ray.get`` raises."""

    def __init__(self, value=None, error=None):
        self._value = value
        self._error = error

    def result(self, timeout=None):
        if isinstance(self._error, _NoReply):
            # Ray would block here for good, and so would the test.
            assert timeout is not None, "ray.get waits forever on a silent teacher"
            raise GetTimeoutError("Get timed out: some object(s) not ready.")
        if self._error is not None:
            raise self._error
        return self._value


class _Remote:
    def __init__(self, function):
        self._function = function

    def remote(self, *args):
        try:
            return _Ref(value=self._function(*args))
        except RuntimeError as error:
            return _Ref(error=error)


class _TeacherEngine:
    """Stands in for ``AtomTeacherEngine``: publishes one entry per row."""

    _gpu_ids = [0]  # noqa: RUF012 -- read-only

    def __init__(self, cluster: Cluster, replica_index: int):
        self._cluster = cluster
        self._replica_index = replica_index
        self._requests = 0
        self.poison = False

    def extract_hidden_state_manifest(self, input_ids, attention_mask):
        self._requests += 1
        lengths = [int(n) for n in attention_mask.sum(dim=1)]
        keys = []
        for row, length in enumerate(lengths):
            ids = input_ids[row, :length].to(torch.int64).clone()
            # Deterministic in the tokens, so a row's features do not depend on
            # which replica or request produced them.
            generator = torch.Generator().manual_seed(int(ids.sum()))
            hidden = torch.randn(length, AUX_LAYERS * HIDDEN, generator=generator)
            if self.poison:
                hidden.fill_(float("nan"))
            key = f"t{self._replica_index}_{self._requests}_{row}"
            self._cluster.published[key] = {
                "hidden_states": hidden.to(torch.bfloat16),
                "input_ids": ids,
                "last_hidden_states": torch.randn(
                    length, HIDDEN, generator=generator
                ).to(torch.bfloat16),
            }
            keys.append(key)
        return {
            "mooncake_keys": keys,
            "sequence_lengths": lengths,
            "sequence_width": int(input_ids.shape[1]),
            "hidden_dim": HIDDEN,
            "num_aux_layers": AUX_LAYERS,
        }


class Cluster:
    """The teachers and the store between them and the draft, in one process."""

    def __init__(self, replicas: int):
        self.published: dict[str, dict[str, torch.Tensor]] = {}
        self.fetched: list[str] = []
        self.removed: list[str] = []
        # (replica_index, batch_id, input_ids, attention_mask, loss_mask)
        self.submitted: list[tuple] = []
        self.poisoned_batches: set[int] = set()
        self.failing_batches: set[int] = set()
        # Batches whose teacher never answers, and how long ``ray.get`` was
        # told to wait for each manifest.
        self.silent_batches: set[int] = set()
        self.reply_timeouts: list[float | None] = []
        self.stores: list = []
        self.ray_init: dict | None = None
        self.actors = {
            f"{ACTOR_PREFIX}-{index}": self._actor_handle(index)
            for index in range(replicas)
        }

    def _actor_handle(self, replica_index: int):
        actor = object.__new__(AtomTeacherRayActor)
        actor.replica_index = replica_index
        actor._engine = _TeacherEngine(self, replica_index)

        def process_prefill_batch(batch_id, input_ids, attention_mask, loss_mask):
            self.submitted.append(
                (
                    replica_index,
                    batch_id,
                    input_ids.clone(),
                    attention_mask.clone(),
                    loss_mask.clone(),
                )
            )
            if batch_id in self.failing_batches:
                raise RuntimeError("teacher exploded")
            if batch_id in self.silent_batches:
                raise _NoReply
            actor._engine.poison = batch_id in self.poisoned_batches
            return actor.process_prefill_batch(
                batch_id, input_ids, attention_mask, loss_mask
            )

        return SimpleNamespace(
            process_prefill_batch=_Remote(process_prefill_batch),
            identity=_Remote(actor.identity),
        )

    def ray_module(self):
        def init(**kwargs):
            self.ray_init = kwargs

        def get(ref, timeout=None):
            if isinstance(ref, list):
                return [item.result(timeout) for item in ref]
            self.reply_timeouts.append(timeout)
            return ref.result(timeout)

        return SimpleNamespace(init=init, get_actor=self.actors.__getitem__, get=get)

    def store_class(self):
        cluster = self

        class Store:
            """Stands in for the draft side's ``EagleMooncakeStore``."""

            def __init__(self, config):
                self.config = config
                self.is_set_up = False
                self.closed = False
                cluster.stores.append(self)

            def setup(self):
                self.is_set_up = True

            def get(self, key, shapes, dtypes, device):
                row = cluster.published[key]
                for name, tensor in row.items():
                    assert tuple(shapes[name]) == tuple(tensor.shape), (key, name)
                    assert dtypes[name] == tensor.dtype, (key, name)
                assert device == torch.device("cpu")
                cluster.fetched.append(key)
                return SimpleNamespace(**{k: v.clone() for k, v in row.items()})

            def remove_eagle3_tensors(self, key, has_last_hidden_states, has_target):
                assert has_last_hidden_states and not has_target
                del cluster.published[key]
                cluster.removed.append(key)

            def close(self):
                self.closed = True

        return Store


def conversation(question: str, answer: str) -> list[dict]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"<think>plan</think>{answer}"},
    ]


def _conversations() -> list[list[dict]]:
    # Distinct lengths, so padding and per-row trimming are exercised.
    return [conversation(f"q{i}", "a" * (i + 1)) for i in range(16)]


_CONFIG = """
policy:
  model_name: {model_dir}
  training_backend: none
  max_total_sequence_length: 512
  train_global_batch_size: 4
  train_micro_batch_size: 2
  learning_rate: 1.0e-2
  min_lr: 1.0e-3
  weight_decay: 0.0
  max_grad_norm: 1.0
  warmup_ratio: 0.0
  lr_decay_style: cosine
algorithm:
  name: spec_distill
  spec_distill:
    draft_type: dspark
    loss_type: dspark
    sequential_mode: streaming_disaggregated
    teacher_replicas: {teacher_replicas}
    teacher_actor_prefix: {actor_prefix}
    stream_prefetch_batches: 2
    teacher_weights_path: {weights_path}
    loss_decay_gamma: 4.0
    num_target_layers: {aux_layers}
    aux_hidden_state_layer_ids: [1, 3]
    anchor_num: 4
  teacher:
    model_name: {model_dir}
    inference_backend: atom
    tensor_parallel_size: 1
    transport: mooncake
  draft:
    from_scratch: true
    num_layers: 2
    num_heads: 4
    num_kv_heads: 4
    ffn_dim: 64
    rms_norm_eps: 1.0e-5
    rope_theta: 50000.0
    dtype: bfloat16
    q_lora_rank: 16
    kv_lora_rank: 8
    qk_nope_head_dim: 8
    qk_rope_head_dim: 8
    v_head_dim: 8
    markov_rank: 8
    enable_confidence_head: true
    confidence_head_with_markov: true
    mask_token_id: {mask_token_id}
    block_size: 3
mooncake:
  master_server_address: 192.0.2.10:50051
  protocol: tcp
  enable_gpu_direct: false
dataset:
  chat_template: kimi-k3
  last_turn_loss_only: "true"
  min_loss_tokens: 1
  num_preprocess_workers: 1
  cache_dir: {cache_dir}
  drop_overlong: true
reward:
  dataset: {dataset_path}
eval:
  enabled: false
checkpointing:
  checkpoint_dir: {checkpoint_dir}
  resume: false
logger:
  log_interval: 1
num_training_steps: 3
seed: 0
"""


class Harness:
    """Builds trainers that talk to one shared stand-in cluster."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path = tmp_path
        self.cluster = Cluster(TEACHER_REPLICAS)
        self.tokenizer = StubTokenizer()

        install_optimizer_manager(monkeypatch)
        monkeypatch.setitem(sys.modules, "ray", self.cluster.ray_module())
        monkeypatch.setattr(
            eagle_mooncake_store, "EagleMooncakeStore", self.cluster.store_class()
        )
        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: self.tokenizer,
        )
        # The compiled flex_attention kernel needs a compiler toolchain; the
        # dense mask expresses the same visibility and runs anywhere.
        monkeypatch.setattr(dspark, "_flex_kernel", lambda: None)
        # The stand-ins hand back CPU tensors and the trainer would otherwise
        # take cuda:<local rank> on a GPU host.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        torch.manual_seed(0)

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        self.weights_path = tmp_path / "teacher_static_weights.pt"
        torch.save(
            {
                "lm_head_weight": torch.randn(VOCAB, HIDDEN).to(torch.bfloat16),
                "embed_weight": torch.randn(VOCAB, HIDDEN).to(torch.bfloat16),
                "norm_weight": torch.ones(HIDDEN, dtype=torch.bfloat16),
                "norm_eps": 1e-5,
            },
            self.weights_path,
        )
        self.dataset_path = tmp_path / "train.jsonl"
        self.dataset_path.write_text(
            "".join(
                json.dumps({"conversations": item}) + "\n" for item in _conversations()
            ),
            encoding="utf-8",
        )
        self.checkpoint_dir = tmp_path / "checkpoints"
        self.config_path = tmp_path / "config.yaml"
        self.config_path.write_text(
            _CONFIG.format(
                model_dir=model_dir,
                teacher_replicas=TEACHER_REPLICAS,
                actor_prefix=ACTOR_PREFIX,
                weights_path=self.weights_path,
                aux_layers=AUX_LAYERS,
                mask_token_id=MASK_TOKEN_ID,
                cache_dir=tmp_path / "cache",
                dataset_path=self.dataset_path,
                checkpoint_dir=self.checkpoint_dir,
            ),
            encoding="utf-8",
        )

    def config(self, *overrides: str) -> AtomRLConfig:
        return AtomRLConfig.from_yaml(self.config_path, overrides=list(overrides))

    def trainer(self, *overrides: str) -> SpecDistillTrainer:
        return SpecDistillTrainer(self.config(*overrides))

    def ready_trainer(self, *overrides: str) -> SpecDistillTrainer:
        trainer = self.trainer(*overrides)
        trainer.setup()
        return trainer
