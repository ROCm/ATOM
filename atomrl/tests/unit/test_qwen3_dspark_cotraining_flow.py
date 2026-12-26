# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import asyncio
import contextlib
import sys
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from torch import nn

_inserted_resource_shim = False
_resource_shim = None
try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    _resource_shim = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )
    sys.modules["resource"] = _resource_shim
    _inserted_resource_shim = True

try:
    from atomrl.core.config import WeightSyncConfig
    from atomrl.draft_capture import DraftCaptureService
    from atomrl.draft_trainer import DraftTrainer, PolicyWeightProvider
    from atomrl.engine.inference.atom_ray_server import ATOMRayServer
    from atomrl.engine.inference.vllm_http_engine import VLLMHttpEngine
    from atomrl.engine.training.fsdp_engine import FSDP2Engine
    from atomrl.models import Qwen3DSparkModel, dspark
    from atomrl.trainer.rl_trainer import RLTrainer
    from atomrl.workers.actor_worker import AtomActorWorker
finally:
    if _inserted_resource_shim and sys.modules.get("resource") is _resource_shim:
        del sys.modules["resource"]

HIDDEN = 8
VOCAB = 32
TAPS = (0, 1)


class _PolicyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.last_output = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = hidden_states + torch.tanh(self.proj(hidden_states))
        self.last_output = output.detach().clone()
        return output


class _PolicyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_PolicyLayer(), _PolicyLayer()])
        self.norm = nn.LayerNorm(HIDDEN)
        self.last_output = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        output = self.norm(hidden_states)
        self.last_output = output.detach().clone()
        return output


class _ToyQwenPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _PolicyBackbone()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.forward_calls = 0
        self.last_token_embeddings = None
        self.last_mask_embedding = None

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del position_ids, attention_mask, use_cache
        self.forward_calls += 1
        token_embeddings = self.embed_tokens(input_ids)
        self.last_token_embeddings = token_embeddings.detach().clone()
        self.last_mask_embedding = self.embed_tokens.weight[VOCAB - 1].detach().clone()
        hidden = self.model(token_embeddings)
        return SimpleNamespace(logits=self.lm_head(hidden))


class _CountingSGD(torch.optim.SGD):
    def __init__(self, params, *, lr: float) -> None:
        super().__init__(params, lr=lr)
        self.step_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure)


class _Ref:
    def __init__(self, name: str, action) -> None:
        self.name = name
        self.action = action


class _Ray:
    drained: ClassVar[list[str]] = []

    @staticmethod
    def wait(refs, num_returns=1, timeout=None):
        del num_returns, timeout
        return [refs[0]], refs[1:]

    @staticmethod
    def get(value):
        if isinstance(value, list):
            return [_Ray.get(item) for item in value]
        if isinstance(value, _Ref):
            _Ray.drained.append(value.name)
            return value.action()
        return value

    @staticmethod
    def cancel(ref, force=False):
        del ref, force


class _Remote:
    def __init__(self, name: str, action) -> None:
        self.name = name
        self.action = action

    def remote(self, *args, **kwargs):
        return _Ref(self.name, lambda: self.action(*args, **kwargs))


class _ServerBackend:
    def __init__(self, events: list, *, fail_draft: bool = False) -> None:
        self.events = events
        self.fail_draft = fail_draft

    @contextlib.contextmanager
    def weight_sync_session(self):
        yield

    def sleep(self, *, level: int) -> None:
        self.events.append(("server_sleep", level))

    def wake_up(self, *, tags: list[str]) -> None:
        self.events.append(("server_wake", tuple(tags)))


class _ServerRemote:
    def __init__(self, server: ATOMRayServer, events: list) -> None:
        self.server = server
        self.events = events
        self.update_weights_from_ipc = _Remote(
            "target_receiver",
            lambda *args, **kwargs: asyncio.run(
                server.update_weights_from_ipc(*args, **kwargs)
            ),
        )
        self.update_draft_weights_from_ipc = _Remote(
            "draft_receiver",
            lambda *args, **kwargs: asyncio.run(
                server.update_draft_weights_from_ipc(*args, **kwargs)
            ),
        )
        self.get_joint_weight_status = _Remote(
            "status",
            server.get_joint_weight_status,
        )
        self.generate_batch = _Remote("generation", self._generate)

    def _generate(self, prompts, _sampling_params):
        self.server._assert_generation_ready()
        self.events.append(("generation", self.server.active_version))
        return [{"token_ids": [7]} for _ in prompts]


class _Manager:
    def __init__(self, server: ATOMRayServer, events: list) -> None:
        self.server = server
        self.events = events
        self.servers = [_ServerRemote(server, events)]
        self.num_replicas = 1
        self.tensor_parallel_size = 1
        self.data_parallel_size = 1

    def drain_all(self) -> None:
        self.events.append(("drain", None))

    def sleep_all(self, level: int) -> None:
        asyncio.run(self.server.sleep(level))

    def wake_all(self, tags: list[str]) -> None:
        asyncio.run(self.server.wake_up(tags))

    def shutdown(self) -> None:
        pass


class _Actors:
    num_workers = 1

    def __init__(self, events: list) -> None:
        self.events = events
        self.sent_versions: list[tuple[str, int]] = []

    def execute_all_async(self, method, **kwargs):
        name = (
            "target_sender" if method == "update_weights_ipc_send" else "draft_sender"
        )
        version = int(kwargs["version"])

        def send():
            self.events.append((name, version))
            self.sent_versions.append((name, version))
            return {"total_s": 0.0}

        return [_Ref(name, send)]

    def execute_all_sync(self, method, **_kwargs):
        assert method == "free_cached_memory"
        return [{}]


def _draft_trainer(policy: nn.Module) -> DraftTrainer:
    model = Qwen3DSparkModel(
        hidden_dim=HIDDEN,
        vocab_size=VOCAB,
        num_heads=2,
        num_kv_heads=1,
        num_layers=1,
        target_layer_ids=TAPS,
        block_size=2,
        ffn_dim=12,
        head_dim=4,
        anchor_num=2,
        markov_rank=4,
        mask_token_id=VOCAB - 1,
        max_position_embeddings=32,
    )
    optimizer = _CountingSGD(model.parameters(), lr=0.01)
    config = SimpleNamespace(
        loss_weight=0.25,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_loss_alpha=1.0,
        loss_decay_gamma=4.0,
    )
    return DraftTrainer(
        model,
        optimizer,
        None,
        config,
        PolicyWeightProvider(policy, target_dtype=torch.float32),
        max_grad_norm=10.0,
        target_layer_ids=TAPS,
        mask_token_id=VOCAB - 1,
    )


def _training_stack(monkeypatch):
    monkeypatch.setattr(dspark, "_flex_kernel", lambda: None)
    torch.manual_seed(7)
    policy = _ToyQwenPolicy()
    policy_optimizer = _CountingSGD(policy.parameters(), lr=0.01)
    draft_trainer = _draft_trainer(policy)

    engine = FSDP2Engine.__new__(FSDP2Engine)
    engine.module = policy
    engine.optimizer = policy_optimizer
    engine.optimizer_config = SimpleNamespace(clip_grad=10.0)
    engine.lr_scheduler = None
    engine.draft_capture_service = DraftCaptureService(
        policy,
        target_layer_ids=TAPS,
        mask_token_id=VOCAB - 1,
    )
    engine.draft_trainer = draft_trainer
    engine.last_optimizer_step_applied = True
    engine.optimizer_grad_norm = lambda: torch.tensor(1.0)
    draft_trainer.compute_grad_norm = lambda: torch.tensor(1.0)

    actor = object.__new__(AtomActorWorker)
    actor._draft_trainer = draft_trainer
    actor._engine = engine
    actor._pol_meta = {}
    return policy, policy_optimizer, draft_trainer, engine, actor


def _controller(monkeypatch, *, fail_draft: bool = False):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    events: list[tuple[str, object]] = []
    server = ATOMRayServer(
        "toy-policy",
        {},
        0,
        draft_cotraining_enabled=True,
    )
    backend = _ServerBackend(events, fail_draft=fail_draft)
    server.engine = backend

    def load_weights(version: int, scope: str = "policy") -> None:
        events.append((f"{scope}_load", version))
        if scope == "draft" and backend.fail_draft:
            raise RuntimeError("draft load failed")

    server._update_weights_from_ipc_sync = load_weights
    manager = _Manager(server, events)
    rollout = VLLMHttpEngine(manager, sleep_level=2, enable_sleep=True)
    actors = _Actors(events)

    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training_backend="fsdp2",
            draft=SimpleNamespace(enabled=True),
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(
                    update_weights_bucket_megabytes=1,
                    use_shm=False,
                    sleep_level=2,
                )
            ),
        ),
        weight_sync=WeightSyncConfig(backend="auto"),
    )
    trainer._ray_rollout_mgr = manager
    trainer._ray_vllm_engine = rollout
    trainer._actor_wg = actors
    trainer._rollout_wg = None
    trainer._rollout_weight_version = 0
    trainer._pending_rollout_weight_version = None
    trainer._joint_weight_sync_fail_stop = False
    trainer._joint_weight_sync_fail_stop_reason = ""
    trainer._joint_resume_refit_required = False
    trainer._last_weight_sync_metrics = {}
    trainer._release_actor_cached_memory = lambda **_kw: events.append(
        ("release_actor_cache", None)
    )
    trainer._collect_rollout_batch = lambda *_: rollout.generate_tokens(
        [[1, 2]], {"max_tokens": 1}
    )
    return trainer, server, actors, events


def _one_actor_microbatch() -> dict[str, object]:
    input_ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "response_mask": torch.ones(1, input_ids.shape[1] - 1),
        "old_log_probs": torch.full((1, input_ids.shape[1] - 1), -3.5),
        "advantages": torch.ones(1, input_ids.shape[1] - 1),
        "draft_loss_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]]),
        "use_packed_forward": True,
        "micro_batch_size": 1,
    }


def test_one_cpu_cycle_connects_rollout_joint_training_publish_and_next_generation(
    monkeypatch,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer, server, actors, events = _controller(monkeypatch)
    policy, policy_optimizer, draft_trainer, engine, actor = _training_stack(
        monkeypatch
    )
    lm_head_before = policy.lm_head.weight.detach().clone()
    embedding_before = policy.embed_tokens.weight.detach().clone()

    rollout = trainer._collect_sync_rollout_and_sleep(0, 1)
    assert rollout == [{"token_ids": [7]}]
    assert events[:4] == [
        ("release_actor_cache", None),
        ("generation", 0),
        ("drain", None),
        ("server_sleep", 2),
    ]
    assert trainer._ray_vllm_engine.residency_state == "asleep"

    seen = {}
    original_compute_loss = draft_trainer.compute_loss

    def observe_draft_loss(teacher_batch):
        seen["teacher_batch"] = teacher_batch
        draft_loss, metrics = original_compute_loss(teacher_batch)
        (draft_head_grad,) = torch.autograd.grad(
            draft_loss,
            policy.lm_head.weight,
            retain_graph=True,
            allow_unused=True,
        )
        seen["draft_head_grad"] = draft_head_grad
        return draft_loss, metrics

    monkeypatch.setattr(draft_trainer, "compute_loss", observe_draft_loss)
    backward_calls = 0
    original_backward = torch.Tensor.backward

    def count_backward(tensor, *args, **kwargs):
        nonlocal backward_calls
        backward_calls += 1
        return original_backward(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", count_backward)
    output = engine.train_batch(_one_actor_microbatch(), actor._policy_loss_fn)

    captured = seen["teacher_batch"]
    assert policy.forward_calls == 1
    assert backward_calls == 1
    assert captured.token_embeddings is not None
    assert captured.mask_embedding is not None
    assert captured.draft_loss_mask.tolist() == [[1, 1, 1, 1, 1, 1, 1, 0]]
    assert captured.aux_hidden_states.shape == (1, 8, len(TAPS) * HIDDEN)
    assert captured.final_hidden_states.shape == (1, 8, HIDDEN)
    torch.testing.assert_close(captured.token_embeddings, policy.last_token_embeddings)
    torch.testing.assert_close(captured.mask_embedding, policy.last_mask_embedding)
    torch.testing.assert_close(
        captured.aux_hidden_states,
        torch.cat(
            [policy.model.layers[layer_id].last_output for layer_id in TAPS],
            dim=-1,
        ),
    )
    torch.testing.assert_close(captured.final_hidden_states, policy.model.last_output)
    for value in (
        captured.token_embeddings,
        captured.mask_embedding,
        captured.aux_hidden_states,
        captured.final_hidden_states,
    ):
        assert not value.requires_grad
        assert value.grad_fn is None
    assert seen["draft_head_grad"] is None
    lm_head_grad = policy.lm_head.weight.grad
    embedding_grad = policy.embed_tokens.weight.grad
    assert lm_head_grad is not None
    assert embedding_grad is not None
    assert torch.isfinite(lm_head_grad).all()
    assert torch.isfinite(embedding_grad).all()
    assert torch.linalg.vector_norm(lm_head_grad) > 0
    assert torch.linalg.vector_norm(embedding_grad) > 0
    assert not torch.equal(policy.lm_head.weight, lm_head_before)
    assert not torch.equal(policy.embed_tokens.weight, embedding_before)
    assert policy_optimizer.step_calls == 1
    assert draft_trainer.optimizer.step_calls == 1
    assert draft_trainer.completed_steps == 1
    assert draft_trainer.joint_local_version == 1
    assert output["metrics"]["draft/loss"][0] > 0

    trainer._sync_weights_ipc()

    assert actors.sent_versions == [
        ("target_sender", 1),
        ("draft_sender", 1),
    ]
    status = server.get_joint_weight_status()
    assert (
        status["target_version"],
        status["draft_version"],
        status["active_version"],
    ) == (1, 1, 1)
    assert trainer._rollout_weight_version == 1
    assert trainer._ray_vllm_engine.residency_state == "awake"
    assert trainer._ray_vllm_engine.generate_tokens([[10, 11]], {"max_tokens": 1}) == [
        {"token_ids": [7]}
    ]
    assert events[-1] == ("generation", 1)


def test_draft_publish_failure_keeps_version_inactive_and_generation_fenced(
    monkeypatch,
):
    trainer, server, actors, _events = _controller(monkeypatch, fail_draft=True)
    trainer._ray_vllm_engine.sleep()

    with pytest.raises(RuntimeError, match="draft load failed"):
        trainer._sync_weights_ipc()

    status = server.get_joint_weight_status()
    assert actors.sent_versions == [
        ("target_sender", 1),
        ("draft_sender", 1),
    ]
    assert (
        status["target_version"],
        status["draft_version"],
        status["active_version"],
    ) == (1, 0, 0)
    assert status["failed"] is True
    assert trainer._ray_vllm_engine.residency_state == "weights_awake_kv_asleep"
    with pytest.raises(RuntimeError, match="not generation-ready"):
        trainer._ray_vllm_engine.generate_tokens([[1]], {"max_tokens": 1})
