# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import os

import pytest
import torch
from atomrl.engine.inference import atom_teacher_ray
from atomrl.engine.inference.atom_teacher_ray import AtomTeacherRayActor

_CONFIG = """
policy:
  model_name: /models/draft-tokenizer
  train_global_batch_size: 16
  max_total_sequence_length: 512
algorithm:
  name: spec_distill
  spec_distill:
    draft_type: dspark
    sequential_mode: streaming_disaggregated
    aux_hidden_state_layer_ids: [1, 3, 5, 7, 9]
  teacher:
    model_name: /models/teacher
    inference_backend: atom
    tensor_parallel_size: 2
    atom:
      enforce_eager: true
      extra_args:
        max_model_len: 512
        enable_chunked_prefill: false
mooncake:
  master_server_address: 192.0.2.10:50051
  protocol: tcp
"""


class _FakeEngine:
    instances: list = []  # noqa: RUF012 -- reset per test by the fixture

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._gpu_ids = kwargs["gpu_ids"]
        self.started = 0
        self.shut_down = 0
        self.manifest_calls = []
        _FakeEngine.instances.append(self)

    def start(self):
        self.started += 1

    def shutdown(self):
        self.shut_down += 1

    def extract_hidden_state_manifest(self, input_ids, attention_mask):
        self.manifest_calls.append((input_ids, attention_mask))
        return {"mooncake_keys": [f"row-{i}" for i in range(input_ids.shape[0])]}

    def get_lm_head_weight(self):
        return torch.full((4, 2), 1.0)

    def get_embed_weight(self):
        return torch.full((4, 2), 2.0)

    def get_norm_weight(self):
        return torch.full((2,), 3.0), 1e-5


@pytest.fixture
def fake_engine(monkeypatch):
    _FakeEngine.instances = []
    monkeypatch.setattr(atom_teacher_ray, "AtomTeacherEngine", _FakeEngine)
    return _FakeEngine


def _config_path(tmp_path, text: str = _CONFIG) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return str(path)


def _actor(tmp_path, *, overrides=(), replica_index=3, text=_CONFIG):
    return AtomTeacherRayActor(
        _config_path(tmp_path, text), list(overrides), replica_index
    )


def test_actor_starts_a_strict_engine_that_only_publishes(tmp_path, fake_engine):
    actor = _actor(tmp_path)

    (engine,) = fake_engine.instances
    assert engine.started == 1
    kwargs = engine.kwargs
    assert kwargs["model_name"] == "/models/teacher"
    assert kwargs["tensor_parallel_size"] == 2
    assert kwargs["gpu_ids"] == [0, 1]
    assert kwargs["transport"] == "mooncake"
    assert kwargs["mooncake_config"] is actor.config.mooncake
    assert kwargs["max_batch_size"] == 16
    assert kwargs["max_seq_len"] == 512
    assert kwargs["aux_layer_ids"] == [1, 3, 5, 7, 9]
    assert kwargs["key_prefix"] == "atom_ray_t3"
    # Hidden states are read on the draft node, never by this process.
    assert kwargs["consume_hidden_states"] is False
    assert kwargs["local_device"] == torch.device("cpu")
    assert kwargs["strict_engine_config"] is True
    assert kwargs["worker_mooncake_from_config"] is True


def test_actor_selects_the_atomrl_runner_and_flattens_extra_args(tmp_path, fake_engine):
    _actor(tmp_path)

    atom_config = fake_engine.instances[0].kwargs["atom_config"]
    assert atom_config == {
        "enforce_eager": True,
        "max_model_len": 512,
        "enable_chunked_prefill": False,
        "runner_qualname": "atomrl.engine.inference.atom_runner_ext.AtomRLModelRunner",
    }


def test_actor_keeps_a_runner_named_in_the_config(tmp_path, fake_engine):
    _actor(
        tmp_path,
        overrides=["algorithm.teacher.atom.extra_args.runner_qualname=pkg.Runner"],
    )

    atom_config = fake_engine.instances[0].kwargs["atom_config"]
    assert atom_config["runner_qualname"] == "pkg.Runner"


def test_actor_leaves_pro_runner_selection_to_the_worker(tmp_path, fake_engine):
    _actor(
        tmp_path,
        overrides=[
            "algorithm.teacher.atom.model_variant=kimi_k3_1_pro",
            "algorithm.teacher.atom.pytorch_alloc_conf=expandable_segments:True",
        ],
    )

    atom_config = fake_engine.instances[0].kwargs["atom_config"]
    assert atom_config["model_variant"] == "kimi_k3_1_pro"
    assert atom_config["pytorch_alloc_conf"] == "expandable_segments:True"
    assert "runner_qualname" not in atom_config


def test_gpu_lookup_does_not_start_ray_outside_a_worker(monkeypatch):
    def fail():
        raise AssertionError("ray.get_gpu_ids() would start a local cluster")

    monkeypatch.setattr(atom_teacher_ray.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(atom_teacher_ray.ray, "get_gpu_ids", fail)

    assert atom_teacher_ray._assigned_gpu_ids() == []


def test_gpu_lookup_reads_the_assignment_inside_a_worker(monkeypatch):
    monkeypatch.setattr(atom_teacher_ray.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(atom_teacher_ray.ray, "get_gpu_ids", lambda: ["4", "5"])

    assert atom_teacher_ray._assigned_gpu_ids() == [4, 5]


def test_actor_uses_the_gpus_ray_assigned(tmp_path, fake_engine, monkeypatch):
    monkeypatch.setattr(atom_teacher_ray, "_assigned_gpu_ids", lambda: [6, 7])

    actor = _actor(tmp_path)

    assert fake_engine.instances[0].kwargs["gpu_ids"] == [6, 7]
    assert actor.identity()["gpu_ids"] == [6, 7]
    assert actor.identity()["replica_index"] == 3


def test_actor_rejects_a_gpu_count_that_is_not_the_tp_size(
    tmp_path, fake_engine, monkeypatch
):
    monkeypatch.setattr(atom_teacher_ray, "_assigned_gpu_ids", lambda: [0, 1, 2])

    with pytest.raises(RuntimeError, match="expected TP=2"):
        _actor(tmp_path)

    assert fake_engine.instances == []


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("algorithm.teacher.inference_backend=hf", "inference_backend=atom"),
        ("algorithm.teacher.transport=mori", "Mooncake transport"),
        ("mooncake.master_server_address=''", "master_server_address"),
    ],
)
def test_actor_rejects_a_config_it_cannot_serve(
    tmp_path, fake_engine, override, message
):
    with pytest.raises(ValueError, match=message):
        _actor(tmp_path, overrides=[override])

    assert fake_engine.instances == []


def test_prefill_batch_preserves_dataset_loss_mask(tmp_path, fake_engine):
    actor = _actor(tmp_path, replica_index=2)
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.tensor([[1, 1, 1]])
    loss_mask = torch.tensor([[0, 1, 1]])

    manifest = actor.process_prefill_batch(7, input_ids, attention_mask, loss_mask)

    ((sent_ids, sent_mask),) = fake_engine.instances[0].manifest_calls
    assert sent_ids.tolist() == [[1, 2, 3]]
    assert sent_mask.tolist() == [[1, 1, 1]]
    assert manifest["mooncake_keys"] == ["row-0"]
    assert manifest["batch_id"] == 7
    assert manifest["replica_index"] == 2
    assert torch.equal(manifest["input_ids"], input_ids)
    assert torch.equal(manifest["attention_mask"], attention_mask)
    assert torch.equal(manifest["loss_mask"], loss_mask)


def test_prefill_batch_rejects_masks_of_another_shape(tmp_path, fake_engine):
    actor = _actor(tmp_path)

    with pytest.raises(ValueError, match="identical shapes"):
        actor.process_prefill_batch(
            0,
            torch.tensor([[1, 2, 3]]),
            torch.tensor([[1, 1, 1]]),
            torch.tensor([[0, 1]]),
        )

    assert fake_engine.instances[0].manifest_calls == []


def test_actor_exposes_only_prefill_api():
    assert hasattr(AtomTeacherRayActor, "process_prefill_batch")
    assert not hasattr(AtomTeacherRayActor, "process_on_policy_batch")
    assert not hasattr(AtomTeacherRayActor, "_build_generated_masks")


def test_export_static_weights_writes_to_given_path(tmp_path, fake_engine):
    actor = _actor(tmp_path)
    target = tmp_path / "shared" / "teacher_static_weights.pt"

    returned = actor.export_static_weights(str(target))

    assert returned == str(target)
    payload = torch.load(target, weights_only=True)
    assert set(payload) == {"lm_head_weight", "embed_weight", "norm_weight", "norm_eps"}
    assert torch.equal(payload["lm_head_weight"], torch.full((4, 2), 1.0))
    assert torch.equal(payload["embed_weight"], torch.full((4, 2), 2.0))
    assert torch.equal(payload["norm_weight"], torch.full((2,), 3.0))
    assert payload["norm_eps"] == 1e-5
    # Written through a temporary file, which must not be left behind.
    assert os.listdir(target.parent) == [target.name]


def test_shutdown_stops_the_engine(tmp_path, fake_engine):
    actor = _actor(tmp_path)

    actor.shutdown()

    assert fake_engine.instances[0].shut_down == 1


def test_pro_actor_cannot_export_static_weights_to_shared_storage(
    tmp_path, fake_engine
):
    actor = _actor(tmp_path)
    actor.config.algorithm.teacher.atom = {"model_variant": "kimi_k3_1_pro"}
    target = tmp_path / "shared" / "teacher_static_weights.pt"
    with pytest.raises(RuntimeError, match="on the draft node"):
        actor.export_static_weights(str(target))
    assert not target.parent.exists()
