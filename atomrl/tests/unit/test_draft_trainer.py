# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Online Qwen3 DSpark co-training and atomic optimizer tests."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.draft_capture import DSparkTeacherBatch
from atomrl.draft_trainer import (
    DraftTrainer,
    PolicyWeightProvider,
    build_qwen3_dspark_trainer,
)
from atomrl.engine.training.base_engine import BaseEngine
from atomrl.engine.training.fsdp_engine import FSDP2Engine
from atomrl.models import Qwen3DSparkModel
from atomrl.workers.actor_worker import (
    AtomActorWorker,
    _build_draft_fsdp_config,
    _resolve_draft_parameter_dtype,
)


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(11, 4)
        self.lm_head = nn.Linear(4, 11, bias=False)
        self.body = nn.Linear(4, 4, bias=False)


class _Draft(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.seen_weights = None

    def forward(self, teacher_batch, *, lm_head_weight, **kwargs):
        self.seen_weights = (lm_head_weight,)
        hidden = self.proj(teacher_batch.final_hidden_states)
        loss = hidden.square().mean()
        return {
            "total_loss": loss,
            "ce_loss": loss.detach() + 1,
            "tv_loss": loss.detach() + 2,
            "conf_loss": loss.detach() + 3,
        }


class _DraftBuilder(_Draft):
    def __init__(self, **_kwargs):
        super().__init__()


def _optimizer_builder(model, _config, *, total_steps, learning_rate=None):
    del total_steps
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


def _teacher() -> DSparkTeacherBatch:
    return DSparkTeacherBatch(
        capture_id=0,
        packed_input_ids=torch.tensor([[1, 2]]),
        packed_position_ids=torch.tensor([[0, 1]]),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([2]),
        document_ids=torch.tensor([[0, 0]]),
        draft_loss_mask=torch.ones(1, 2),
        aux_hidden_states=torch.randn(1, 2, 4),
        final_hidden_states=torch.randn(1, 2, 4),
    )


def _draft_config(**overrides):
    values = {
        "loss_weight": 0.25,
        "learning_rate": 1e-3,
        "ce_loss_alpha": 0.1,
        "l1_loss_alpha": 0.9,
        "confidence_loss_alpha": 1.0,
        "loss_decay_gamma": 4.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _trainer(policy=None, draft=None):
    policy = policy or _Policy()
    draft = draft or _Draft()
    optimizer = torch.optim.SGD(draft.parameters(), lr=0.1)
    return DraftTrainer(
        draft,
        optimizer,
        torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
        _draft_config(),
        PolicyWeightProvider(policy, target_dtype=draft.proj.weight.dtype),
        max_grad_norm=1.0,
    )


def test_separate_parameters_optimizer_and_combined_backward():
    policy = _Policy()
    trainer = _trainer(policy)
    policy_ids = {id(param) for param in policy.parameters()}
    draft_ids = {id(param) for param in trainer.model.parameters()}
    optimizer_ids = {
        id(param)
        for group in trainer.optimizer.param_groups
        for param in group["params"]
    }

    assert policy_ids.isdisjoint(draft_ids)
    assert optimizer_ids == draft_ids
    assert not any(
        name.startswith(("embed_tokens.", "lm_head."))
        for name, _ in trainer.model.named_parameters()
    )

    policy_loss = policy.body.weight.square().mean()
    draft_loss, _ = trainer.compute_loss(_teacher())
    (policy_loss + draft_loss).backward()

    assert policy.body.weight.grad is not None
    assert trainer.model.proj.weight.grad is not None
    assert policy.model.embed_tokens.weight.grad is None
    assert policy.lm_head.weight.grad is None
    assert all(not weight.requires_grad for weight in trainer.model.seen_weights)


def test_policy_lm_head_snapshot_once_per_train_batch():
    policy = _Policy()
    provider = PolicyWeightProvider(policy, target_dtype=torch.float32)
    trainer = _trainer(policy)
    trainer.weight_provider = provider

    trainer.begin_train_batch()
    first, _ = trainer.compute_loss(_teacher())
    second, _ = trainer.compute_loss(_teacher())
    assert first.requires_grad and second.requires_grad
    assert provider.snapshot_count == 1

    trainer.finish_train_batch(step_applied=True)
    trainer.begin_train_batch()
    trainer.compute_loss(_teacher())
    assert provider.snapshot_count == 2


def test_packed_microbatch_metadata_is_sampled_once_and_uses_one_dp_denominator(
    monkeypatch,
):
    class PreparedDraft(_Draft):
        def __init__(self):
            super().__init__()
            self.prepared = []
            self.forward_metadata = []

        def prepare_loss_metadata(
            self,
            input_ids,
            loss_mask,
            decay_gamma,
            *,
            document_ids,
            position_ids,
        ):
            del decay_gamma, document_ids, position_ids
            metadata = {
                "anchors": torch.tensor([[len(self.prepared)]]),
                "block_keep_mask": torch.tensor([[True]]),
                "local_den": loss_mask.sum(),
            }
            self.prepared.append((input_ids.clone(), loss_mask.clone()))
            return metadata

        def forward(
            self,
            teacher_batch,
            *,
            lm_head_weight,
            loss_metadata,
            global_denominator,
            **kwargs,
        ):
            self.forward_metadata.append((loss_metadata, global_denominator))
            return super().forward(
                teacher_batch, lm_head_weight=lm_head_weight, **kwargs
            )

    draft = PreparedDraft()
    trainer = _trainer(draft=draft)
    packed = SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.tensor([[0, 1, 2]]),
        seq_lens=torch.tensor([3]),
    )
    micros = [
        {"_packed": packed, "draft_loss_mask": torch.tensor([[1.0, 1.0, 0.0]])},
        {"_packed": packed, "draft_loss_mask": torch.zeros(1, 3)},
    ]
    collectives = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def all_reduce(value, op=None):
        collectives.append((value.clone(), op))
        value.add_(5)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    trainer.prepare_microbatch_loss_metadata(micros)
    trainer.compute_loss(_teacher())
    trainer.compute_loss(_teacher())

    assert len(draft.prepared) == 2
    assert len(collectives) == 1
    assert collectives[0][0].item() == 2
    assert [item[0] for item in draft.forward_metadata] == [
        micros[0]["_draft_loss_metadata"],
        micros[1]["_draft_loss_metadata"],
    ]
    assert all(item[1].item() == 7 for item in draft.forward_metadata)
    assert micros[1]["_draft_loss_metadata"]["local_den"].item() == 0

    trainer.finish_train_batch(step_applied=False)
    assert all("_draft_loss_metadata" not in micro for micro in micros)


def test_uneven_microbatch_split_has_identical_draft_gradient_and_update():
    from atomrl.engine.training.packing import pack_sequences

    class NormalizedDraft(_Draft):
        def prepare_loss_metadata(
            self,
            input_ids,
            loss_mask,
            decay_gamma,
            *,
            document_ids,
            position_ids,
        ):
            del input_ids, decay_gamma, document_ids, position_ids
            return {
                "anchors": torch.zeros(1, 1, dtype=torch.long),
                "block_keep_mask": torch.ones(1, 1, dtype=torch.bool),
                "local_den": loss_mask.sum(),
            }

        def forward(
            self,
            teacher_batch,
            *,
            lm_head_weight,
            loss_metadata,
            global_denominator,
            **kwargs,
        ):
            del lm_head_weight, loss_metadata, kwargs
            numerator = (
                teacher_batch.packed_input_ids.float() * teacher_batch.draft_loss_mask
            ).sum() * self.proj.weight.sum()
            loss = numerator / global_denominator
            return {"total_loss": loss}

    input_ids = torch.tensor(
        [
            [0, 0, 1, 2],
            [0, 3, 4, 5],
            [6, 7, 8, 9],
        ]
    )
    attention_mask = input_ids.ne(0).long()
    draft_loss_mask = attention_mask.float()

    def run(max_tokens):
        torch.manual_seed(7)
        draft = NormalizedDraft()
        trainer = _trainer(draft=draft)
        engine = FSDP2Engine.__new__(FSDP2Engine)
        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "draft_loss_mask": draft_loss_mask,
            "max_token_len_per_gpu": max_tokens,
        }
        micros = FSDP2Engine._prepare_micro_batches(engine, data)
        for micro in micros:
            micro["_packed"] = pack_sequences(
                micro["input_ids"], micro["attention_mask"]
            )
        trainer.begin_train_batch()
        trainer.prepare_microbatch_loss_metadata(micros)
        total = torch.zeros(())
        for index, micro in enumerate(micros):
            packed = micro["_packed"]
            metadata = micro["_draft_loss_metadata"]
            teacher = DSparkTeacherBatch(
                capture_id=index,
                packed_input_ids=packed.input_ids,
                packed_position_ids=packed.position_ids,
                cu_seqlens=packed.cu_seqlens,
                seq_lens=packed.seq_lens,
                document_ids=torch.zeros_like(packed.input_ids),
                draft_loss_mask=torch.ones_like(packed.input_ids, dtype=torch.float),
                aux_hidden_states=torch.zeros(1, packed.input_ids.shape[1], 4),
                final_hidden_states=torch.zeros(1, packed.input_ids.shape[1], 4),
            )
            loss, _ = trainer.compute_loss(teacher)
            total = total + loss
            assert metadata["local_den"] > 0
        total.backward()
        gradient = draft.proj.weight.grad.detach().clone()
        trainer.apply_optimizer_step()
        updated = draft.proj.weight.detach().clone()
        trainer.finish_train_batch(step_applied=True)
        return len(micros), gradient, updated

    whole_count, whole_gradient, whole_updated = run(None)
    split_count, split_gradient, split_updated = run(6)

    assert (whole_count, split_count) == (1, 2)
    torch.testing.assert_close(split_gradient, whole_gradient)
    torch.testing.assert_close(split_updated, whole_updated)


def test_dp_ranks_use_same_collective_order_with_dummy_microbatches(monkeypatch):
    from atomrl.engine.training.packing import pack_sequences

    class MetadataDraft(_Draft):
        def prepare_loss_metadata(
            self,
            input_ids,
            loss_mask,
            decay_gamma,
            *,
            document_ids,
            position_ids,
        ):
            del input_ids, decay_gamma, document_ids, position_ids
            return {
                "anchors": torch.zeros(1, 1, dtype=torch.long),
                "block_keep_mask": torch.ones(1, 1, dtype=torch.bool),
                "local_den": loss_mask.sum(),
            }

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)

    def run(attention_mask):
        collectives = []

        def all_reduce(value, op=None):
            collectives.append(op)
            if op == torch.distributed.ReduceOp.MAX:
                value.fill_(3)
            elif op == torch.distributed.ReduceOp.SUM:
                value.fill_(15)

        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
        engine = FSDP2Engine.__new__(FSDP2Engine)
        engine._device_or_cuda = lambda: torch.device("cpu")
        batches = engine._prepare_micro_batches(
            {
                "input_ids": torch.arange(12).reshape(3, 4),
                "attention_mask": attention_mask,
                "response_mask": attention_mask,
                "draft_loss_mask": attention_mask.float(),
                "max_token_len_per_gpu": 4,
            }
        )
        for batch in batches:
            batch["_packed"] = pack_sequences(
                batch["input_ids"], batch["attention_mask"]
            )
        trainer = _trainer(draft=MetadataDraft())
        trainer.prepare_microbatch_loss_metadata(batches)
        local_denominators = [
            batch["_draft_loss_metadata"]["local_den"].item() for batch in batches
        ]
        return collectives, local_denominators, trainer._global_loss_denominator

    dense = torch.ones(3, 4, dtype=torch.long)
    sparse = torch.tensor([[0, 0, 0, 1]] * 3)
    dense_ops, dense_denominators, dense_global = run(dense)
    sparse_ops, sparse_denominators, sparse_global = run(sparse)

    expected_ops = [
        torch.distributed.ReduceOp.MAX,
        torch.distributed.ReduceOp.SUM,
    ]
    assert dense_ops == sparse_ops == expected_ops
    assert dense_denominators == [4, 4, 4]
    assert sparse_denominators == [3, 0, 0]
    assert dense_global.item() == sparse_global.item() == 15


def test_dtensor_lm_head_gathers_once_per_train_batch_and_casts():
    class FakeDTensor:
        def __init__(self, tensor, events=None):
            self.tensor = tensor
            self.calls = 0
            self.events = [] if events is None else events

        def to(self, *, dtype):
            self.events.append(("cast", dtype))
            return FakeDTensor(self.tensor.to(dtype), self.events)

        def full_tensor(self):
            self.events.append(("gather", self.tensor.dtype))
            self.calls += 1
            return self.tensor

    policy = _Policy()
    head = FakeDTensor(policy.lm_head.weight)
    provider = PolicyWeightProvider(
        policy,
        target_dtype=torch.bfloat16,
        parameter_resolver=lambda _: head,
        dtensor_type=FakeDTensor,
    )

    provider.begin_train_batch()
    first = provider.snapshot()
    second = provider.snapshot()
    assert head.events == [
        ("cast", torch.bfloat16),
        ("gather", torch.bfloat16),
    ]
    assert first is second
    assert first.dtype is torch.bfloat16
    assert first.untyped_storage().nbytes() == policy.lm_head.weight.numel() * 2

    provider.invalidate()
    provider.begin_train_batch()
    provider.snapshot()
    assert head.events[-2:] == [
        ("cast", torch.bfloat16),
        ("gather", torch.bfloat16),
    ]


def test_plain_fp32_lm_head_snapshot_casts_to_draft_dtype():
    policy = _Policy()
    provider = PolicyWeightProvider(policy, target_dtype=torch.bfloat16)

    snapshot = provider.snapshot()

    assert snapshot.dtype is torch.bfloat16
    assert snapshot.shape == policy.lm_head.weight.shape
    assert snapshot.untyped_storage().nbytes() == policy.lm_head.weight.numel() * 2


def test_draft_grad_norm_uses_optimizer_nan_sanitization():
    trainer = _trainer()
    trainer.model.proj.weight.grad = torch.full_like(
        trainer.model.proj.weight, float("nan")
    )
    trainer.optimizer.clip_grad_norm = lambda _: torch.tensor(0.0)

    norm = trainer.compute_grad_norm()

    assert norm == 0


def test_draft_grad_norm_materializes_dtensor_scalar():
    class FakeNorm:
        def __init__(self):
            self.calls = 0

        def full_tensor(self):
            self.calls += 1
            return torch.tensor(2.0)

    trainer = _trainer()
    fake_norm = FakeNorm()
    trainer.optimizer.clip_grad_norm = lambda _: fake_norm

    norm = trainer.compute_grad_norm()

    assert norm == 2
    assert fake_norm.calls == 1


class _CountingScheduler:
    def __init__(self):
        self.last_epoch = 0

    def step(self):
        self.last_epoch += 1

    def get_last_lr(self):
        return [0.1]


class _AtomicEngine(BaseEngine):
    def __init__(self, policy_finite=True, draft_finite=True, enabled=True):
        self.policy = nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.SGD([self.policy], lr=0.1)
        self.policy_finite = policy_finite
        self.policy_steps = 0
        self.policy_scheduler = _CountingScheduler()
        self.draft_trainer = _trainer() if enabled else None
        self.draft_finite = draft_finite
        self.draft_steps = 0
        if self.draft_trainer is not None:

            def counted_step(*_args, **_kwargs):
                self.draft_steps += 1

            self.draft_trainer.optimizer.register_step_post_hook(counted_step)
            self.draft_trainer.compute_grad_norm = lambda: torch.tensor(
                float(self.draft_finite)
                if isinstance(self.draft_finite, float)
                else (1.0 if self.draft_finite else float("nan"))
            )

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def optimizer_grad_norm(self):
        return torch.tensor(1.0 if self.policy_finite else float("nan"))

    def optimizer_apply_step(self):
        self.policy_steps += 1
        self.optimizer.step()

    def optimizer_step(self):
        if self.policy_finite:
            self.optimizer_apply_step()
            return 1.0
        return float("nan")

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        loss = self.policy.square()
        if self.draft_trainer is not None:
            draft_loss, _ = self.draft_trainer.compute_loss(_teacher())
            loss = loss + draft_loss
        loss.backward()
        return {"metrics": {}}

    def is_mp_src_rank_with_outputs(self):
        return True


@pytest.mark.parametrize(
    ("policy_finite", "draft_finite", "policy_steps", "draft_steps"),
    [
        (True, True, 1, 1),
        # A bad policy gradient skips both: one bad batch updates neither.
        (False, True, 0, 0),
        # The draft never gates the policy: a non-finite or empty (exactly 0)
        # draft gradient skips only the draft.
        (True, False, 1, 0),
        (True, 0.0, 1, 0),
    ],
)
def test_draft_gradient_never_blocks_the_policy_step(
    policy_finite, draft_finite, policy_steps, draft_steps
):
    engine = _AtomicEngine(policy_finite, draft_finite)
    output = engine.train_batch({}, lambda *_: None)
    policy_scheduler_epoch = engine.policy_scheduler.last_epoch
    engine.lr_scheduler = engine.policy_scheduler
    FSDP2Engine.lr_scheduler_step(engine)

    assert engine.policy_steps == policy_steps
    assert engine.draft_steps == draft_steps
    assert engine.last_optimizer_step_applied is bool(policy_steps)
    assert output["metrics"]["optimizer_step_applied"] == float(policy_steps)
    assert output["metrics"]["draft/optimizer_step_applied"] == float(draft_steps)
    assert output["metrics"]["grad_norm"] == pytest.approx(
        1.0 if policy_finite else float("nan"), nan_ok=True
    )
    assert output["metrics"]["draft/grad_norm"] == pytest.approx(
        (
            float(draft_finite)
            if isinstance(draft_finite, float)
            else (1.0 if draft_finite else float("nan"))
        ),
        nan_ok=True,
    )
    assert engine.draft_trainer.scheduler.last_epoch == draft_steps
    assert engine.policy_scheduler.last_epoch == policy_scheduler_epoch + policy_steps
    # One joint version per applied policy step; the draft counter follows its
    # own optimizer.
    assert engine.draft_trainer.joint_local_version == policy_steps
    assert engine.draft_trainer.completed_steps == draft_steps
    if not draft_steps:
        assert engine.draft_trainer.weight_provider._snapshot is None


def test_draft_train_batch_exception_releases_snapshot_and_gradients():
    engine = _AtomicEngine()

    def fail_after_draft_forward(data, loss_function, forward_only=False):
        del data, loss_function, forward_only
        draft_loss, _ = engine.draft_trainer.compute_loss(_teacher())
        (engine.policy.square() + draft_loss).backward()
        raise RuntimeError("forward failed")

    engine.forward_backward_batch = fail_after_draft_forward

    with pytest.raises(RuntimeError, match="forward failed"):
        engine.train_batch({}, lambda *_: None)

    assert engine.draft_trainer.weight_provider._snapshot is None
    assert engine.policy.grad is None
    assert all(
        parameter.grad is None for parameter in engine.draft_trainer.model.parameters()
    )


def test_draft_optimizer_exception_after_policy_step_is_fail_stop():
    engine = _AtomicEngine()
    draft_scheduler_epoch = engine.draft_trainer.scheduler.last_epoch

    def fail_draft_step():
        raise RuntimeError("draft optimizer failed")

    engine.draft_trainer.apply_optimizer_step = fail_draft_step

    with pytest.raises(RuntimeError, match="restart worker from the last checkpoint"):
        engine.train_batch({}, lambda *_: None)

    assert engine.policy_steps == 1
    assert engine.draft_steps == 0
    assert engine.draft_trainer.scheduler.last_epoch == draft_scheduler_epoch


def test_policy_optimizer_exception_leaves_the_draft_untouched():
    engine = _AtomicEngine()
    draft_scheduler_epoch = engine.draft_trainer.scheduler.last_epoch

    def fail_policy_step():
        raise ValueError("policy optimizer failed")

    engine.optimizer_apply_step = fail_policy_step

    with pytest.raises(ValueError, match="policy optimizer failed"):
        engine.train_batch({}, lambda *_: None)

    assert engine.draft_steps == 0
    assert engine.draft_trainer.scheduler.last_epoch == draft_scheduler_epoch
    assert engine.draft_trainer.joint_local_version == 0


def test_disabled_engine_behavior_is_unchanged():
    engine = _AtomicEngine(enabled=False)
    output = engine.train_batch({}, lambda *_: None)
    assert engine.policy_steps == 1
    assert engine.last_optimizer_step_applied is True
    assert output["metrics"] == {"grad_norm": 1.0}


def test_disabled_nonfinite_preserves_legacy_scheduler_advancement():
    engine = _AtomicEngine(policy_finite=False, enabled=False)

    output = engine.train_batch({}, lambda *_: None)
    scheduler_epoch = engine.policy_scheduler.last_epoch
    engine.lr_scheduler = engine.policy_scheduler
    FSDP2Engine.lr_scheduler_step(engine)

    assert engine.policy_steps == 0
    assert engine.last_optimizer_step_applied is True
    assert not torch.isfinite(torch.tensor(output["metrics"]["grad_norm"]))
    assert engine.policy_scheduler.last_epoch == scheduler_epoch + 1


def test_detaching_draft_ignores_stale_rejected_step_flag():
    engine = _AtomicEngine(policy_finite=False, enabled=True)
    engine.train_batch({}, lambda *_: None)
    assert engine.last_optimizer_step_applied is False
    engine.draft_trainer = None
    scheduler_epoch = engine.policy_scheduler.last_epoch
    engine.lr_scheduler = engine.policy_scheduler

    FSDP2Engine.lr_scheduler_step(engine)

    assert engine.policy_scheduler.last_epoch == scheduler_epoch + 1


def test_policy_loss_consumes_teacher_once_and_namespaces_metrics(monkeypatch):
    worker = object.__new__(AtomActorWorker)
    worker._pol_meta = {
        "algorithm": "grpo",
        "batch_num_tokens": 1,
        "dp_size": 1,
    }
    worker._engine = SimpleNamespace(get_data_parallel_group=lambda: None)
    worker._draft_trainer = SimpleNamespace(
        loss_weight=0.25,
        compute_loss=lambda teacher: (
            torch.tensor(2.0, requires_grad=True),
            {"ce_loss": torch.tensor(3.0), "accept": 4.0},
        ),
    )
    monkeypatch.setattr(
        "atomrl.workers.actor_worker.asymmetric_clip_loss",
        lambda *args, **kwargs: args[0].sum(),
    )
    output = {
        "log_probs": torch.tensor([[1.0]], requires_grad=True),
        "draft_teacher_batch": _teacher(),
    }
    data = {
        "old_log_probs": torch.zeros(1, 1),
        "advantages": torch.ones(1, 1),
        "response_mask": torch.ones(1, 1),
    }

    loss, metrics = worker._policy_loss_fn(output, data)

    assert loss.item() == pytest.approx(1.5)
    assert "draft_teacher_batch" not in output
    assert metrics["draft/ce_loss"] == 3.0
    assert metrics["draft/accept"] == 4.0
    with pytest.raises(RuntimeError, match="teacher batch"):
        worker._policy_loss_fn(output, data)


def test_online_draft_rejects_sft():
    worker = object.__new__(AtomActorWorker)
    worker._pol_meta = {"task_type": "sft"}
    worker._engine = SimpleNamespace(get_data_parallel_group=lambda: None)
    worker._draft_trainer = SimpleNamespace()
    with pytest.raises(NotImplementedError, match="SFT"):
        worker._policy_loss_fn(
            {"log_probs": torch.ones(1, 1)},
            {"attention_mask": torch.ones(1, 2)},
        )


def _nested_draft_config(**overrides):
    values = {
        "architectures": ["Qwen3DSparkModel"],
        "hidden_size": 4,
        "vocab_size": 11,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 8,
        "block_size": 3,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "max_position_embeddings": 64,
        "markov_rank": 2,
        "dflash_config": {"target_layer_ids": [0, 2], "mask_token_id": 10},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_nested_dflash_config_taps_are_validated_against_the_policy_taps():
    from atomrl.draft_trainer import _validate_geometry

    policy_config = SimpleNamespace(hidden_size=4, vocab_size=11, num_hidden_layers=3)

    _validate_geometry(_nested_draft_config(), policy_config, (0, 2))
    with pytest.raises(ValueError, match="do not match"):
        _validate_geometry(_nested_draft_config(), policy_config, (1, 2))


def _build_from_hf_config(monkeypatch, hf_config, factory=None, draft_config=None):
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download", lambda **kwargs: "/snapshots/draft"
    )
    return build_qwen3_dspark_trainer(
        _Policy(),
        SimpleNamespace(
            hidden_size=4,
            vocab_size=11,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            num_hidden_layers=3,
            intermediate_size=8,
            rms_norm_eps=1e-6,
            rope_theta=10000,
            max_position_embeddings=64,
        ),
        draft_config
        or _draft_config(model_name="draft", target_layer_ids=[0, 2], num_anchors=2),
        total_steps=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        config_loader=lambda path: hf_config,
        model_factory=factory or (lambda **kwargs: _Draft()),
        checkpoint_loader=lambda model, path: None,
        optimizer_builder=lambda model, config, *, total_steps, learning_rate=None: (
            torch.optim.SGD(model.parameters(), lr=0.1),
            torch.optim.lr_scheduler.LambdaLR(
                torch.optim.SGD(model.parameters(), lr=0.1), lambda _: 1.0
            ),
        ),
        world_size=2,
        fsdp_config={
            "param_dtype": "bf16",
            "reduce_dtype": "fp32",
            "param_offload": False,
            "reshard_after_forward": False,
            "strategy": "replicate",
        },
        distributed_wrapper=lambda model, config: model,
    )


def test_nested_dflash_config_mask_token_reaches_the_model(monkeypatch):
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return _Draft()

    trainer = _build_from_hf_config(monkeypatch, _nested_draft_config(), factory)

    assert trainer.mask_token_id == 10
    assert seen["mask_token_id"] == 10
    assert seen["markov_rank"] == 2


def test_unset_taps_come_from_the_draft_checkpoint(monkeypatch):
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return _Draft()

    trainer = _build_from_hf_config(
        monkeypatch,
        _nested_draft_config(),
        factory,
        draft_config=_draft_config(
            model_name="draft", target_layer_ids=None, num_anchors=2
        ),
    )

    assert trainer.target_layer_ids == (0, 2)
    assert seen["target_layer_ids"] == (0, 2)


def test_unset_taps_need_a_checkpoint_that_declares_them(monkeypatch):
    with pytest.raises(ValueError, match="policy.draft.target_layer_ids"):
        _build_from_hf_config(
            monkeypatch,
            _nested_draft_config(dflash_config={"mask_token_id": 10}),
            draft_config=_draft_config(
                model_name="draft", target_layer_ids=None, num_anchors=2
            ),
        )


def test_builder_refuses_a_draft_without_a_mask_token(monkeypatch):
    config = _nested_draft_config(dflash_config={"target_layer_ids": [0, 2]})

    with pytest.raises(ValueError, match="mask_token_id"):
        _build_from_hf_config(monkeypatch, config)


def test_builder_refuses_a_draft_without_a_block_size(monkeypatch):
    with pytest.raises(ValueError, match="block_size"):
        _build_from_hf_config(monkeypatch, _nested_draft_config(block_size=None))


def test_builder_strictly_validates_geometry_loads_and_full_shards(monkeypatch):
    policy = _Policy()
    policy_config = SimpleNamespace(
        hidden_size=4,
        vocab_size=11,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        num_hidden_layers=3,
        intermediate_size=8,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        max_position_embeddings=64,
    )
    draft_hf_config = SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        hidden_size=4,
        vocab_size=11,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        num_hidden_layers=1,
        intermediate_size=8,
        target_layer_ids=[0, 2],
        block_size=3,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        max_position_embeddings=64,
        markov_rank=2,
        mask_token_id=10,
    )
    draft_config = _draft_config(
        model_name="draft",
        target_layer_ids=[0, 2],
        num_anchors=2,
    )
    calls = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kwargs: calls.append(("snapshot", kwargs)) or "/snapshots/draft",
    )

    class DraftFactory(_Draft):
        def __init__(self, **kwargs):
            super().__init__()
            calls.append(("factory", kwargs))

        def to(self, *args, **kwargs):
            calls.append(("to", args, kwargs))
            return self

    def config_loader(path):
        calls.append(("config", path))
        return draft_hf_config

    def optimizer_builder(model, config, *, total_steps, learning_rate=None):
        calls.append(("optimizer", learning_rate, total_steps))
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    trainer = build_qwen3_dspark_trainer(
        policy,
        policy_config,
        draft_config,
        total_steps=7,
        device=torch.device("cpu"),
        dtype=torch.float32,
        config_loader=config_loader,
        model_factory=DraftFactory,
        checkpoint_loader=lambda model, path: calls.append(("load", model, path)),
        optimizer_builder=optimizer_builder,
        world_size=2,
        fsdp_config={
            "param_dtype": "bf16",
            "reduce_dtype": "fp32",
            "param_offload": True,
            "reshard_after_forward": False,
            "strategy": "replicate",
        },
        distributed_wrapper=lambda model, config: calls.append(("wrap", model, config))
        or model,
    )

    assert isinstance(trainer, DraftTrainer)
    assert trainer.target_layer_ids == (0, 2)
    assert trainer.mask_token_id == 10
    assert trainer.weight_provider.target_dtype is torch.float32
    assert [call[0] for call in calls].count("load") == 1
    snapshot_call = next(call for call in calls if call[0] == "snapshot")[1]
    assert snapshot_call["repo_id"] == "draft"
    assert set(snapshot_call["allow_patterns"]) == {
        "config.json",
        "*.safetensors",
        "*.safetensors.index.json",
    }
    assert next(call for call in calls if call[0] == "config")[1] == (
        "/snapshots/draft"
    )
    assert [call[0] for call in calls].index("snapshot") < [
        call[0] for call in calls
    ].index("config")
    assert [call[0] for call in calls].count("wrap") == 1
    assert next(call for call in calls if call[0] == "load")[2] == "/snapshots/draft"
    wrap_config = next(call for call in calls if call[0] == "wrap")[2]
    assert wrap_config == {
        "enabled": True,
        "strategy": "full_shard",
        "param_dtype": "bf16",
        "reduce_dtype": "fp32",
        "param_offload": True,
        "reshard_after_forward": False,
    }
    assert ("optimizer", 1e-3, 7) in calls

    bad_policy = SimpleNamespace(**vars(policy_config))
    bad_policy.hidden_size = 8
    with pytest.raises(ValueError, match="hidden_size"):
        build_qwen3_dspark_trainer(
            policy,
            bad_policy,
            draft_config,
            total_steps=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            config_loader=lambda _: draft_hf_config,
            model_factory=DraftFactory,
            checkpoint_loader=lambda *_: None,
            checkpoint_path_resolver=lambda model_id: f"/snapshots/{model_id}",
            optimizer_builder=optimizer_builder,
            world_size=1,
        )


def test_builder_loads_official_confidence_head_when_confidence_loss_is_zero(
    tmp_path,
):
    model_kwargs = {
        "hidden_dim": 4,
        "vocab_size": 11,
        "num_heads": 2,
        "num_kv_heads": 1,
        "num_layers": 1,
        "target_layer_ids": (0, 2),
        "block_size": 3,
        "ffn_dim": 8,
        "head_dim": 2,
        "anchor_num": 2,
        "markov_rank": 2,
        "mask_token_id": 10,
        "max_position_embeddings": 64,
    }
    source = Qwen3DSparkModel(**model_kwargs)
    tensors = {
        name: parameter.detach().clone()
        for name, parameter in source.named_parameters()
    }
    tensors["embed_tokens.weight"] = torch.randn(11, 4)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    trainer = build_qwen3_dspark_trainer(
        _Policy(),
        SimpleNamespace(
            hidden_size=4,
            vocab_size=11,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            num_hidden_layers=3,
        ),
        _draft_config(
            model_name=str(tmp_path),
            target_layer_ids=[0, 2],
            num_anchors=2,
            confidence_loss_alpha=0.0,
        ),
        total_steps=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        config_loader=lambda _: SimpleNamespace(
            architectures=["Qwen3DSparkModel"],
            hidden_size=4,
            vocab_size=11,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            num_hidden_layers=1,
            intermediate_size=8,
            target_layer_ids=[0, 2],
            block_size=3,
            markov_rank=2,
            mask_token_id=10,
            max_position_embeddings=64,
        ),
        optimizer_builder=_optimizer_builder,
        world_size=1,
    )

    assert trainer.model.confidence_head is not None
    for name, expected in source.named_parameters():
        assert torch.equal(dict(trainer.model.named_parameters())[name], expected), name


def test_builder_keeps_local_checkpoint_directory(tmp_path):
    local_checkpoint = tmp_path / "draft"
    local_checkpoint.mkdir()
    calls = []

    build_qwen3_dspark_trainer(
        _Policy(),
        SimpleNamespace(
            hidden_size=4,
            vocab_size=11,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            num_hidden_layers=3,
        ),
        _draft_config(
            model_name=str(local_checkpoint),
            target_layer_ids=[0, 2],
            num_anchors=2,
        ),
        total_steps=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        config_loader=lambda path: calls.append(("config", path))
        or SimpleNamespace(
            architectures=["Qwen3DSparkModel"],
            hidden_size=4,
            vocab_size=11,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            num_hidden_layers=1,
            intermediate_size=8,
            target_layer_ids=[0, 2],
            block_size=3,
            mask_token_id=10,
        ),
        model_factory=_DraftBuilder,
        checkpoint_loader=lambda _model, path: calls.append(("load", path)),
        checkpoint_path_resolver=lambda _: pytest.fail(
            "local directories must not be downloaded"
        ),
        optimizer_builder=_optimizer_builder,
        world_size=1,
    )

    assert calls == [
        ("config", str(local_checkpoint)),
        ("load", str(local_checkpoint)),
    ]


def test_draft_dtype_prefers_explicit_fsdp_dtype_then_policy_parameter():
    policy = _Policy().to(dtype=torch.float32)

    assert _resolve_draft_parameter_dtype(policy, "bf16") is torch.bfloat16
    assert _resolve_draft_parameter_dtype(policy, None) is torch.float32


def test_actor_draft_fsdp_config_uses_engine_resolved_settings():
    engine = SimpleNamespace(
        _make_fsdp_config=lambda: {
            "enabled": True,
            "param_dtype": "bf16",
            "reduce_dtype": "fp32",
            "reshard_after_forward": True,
            "param_offload": False,
        }
    )
    policy_fsdp = {
        "param_dtype": "fp16",
        "reshard_after_forward": False,
        "param_offload": True,
        "optimizer_offload": True,
    }

    actual = _build_draft_fsdp_config(engine, {"fsdp_cfg": policy_fsdp})

    assert actual == {
        "enabled": True,
        "strategy": "full_shard",
        "param_dtype": "bf16",
        "reduce_dtype": "fp32",
        "reshard_after_forward": True,
        "param_offload": False,
    }
    assert policy_fsdp["optimizer_offload"] is True


def test_policy_lm_head_snapshot_owns_its_storage_when_dtype_matches():
    # An unsharded FSDP2 parameter is a reusable all-gather buffer, so a
    # same-dtype snapshot must not alias the policy tensor.
    policy = _Policy()
    provider = PolicyWeightProvider(policy, target_dtype=torch.float32)
    head = provider.parameter_resolver(policy)

    snapshot = provider.snapshot()

    assert snapshot.dtype == head.dtype
    assert snapshot.data_ptr() != head.data_ptr()
    assert torch.equal(snapshot, head)
