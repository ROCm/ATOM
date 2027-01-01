# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for packed policy-teacher feature capture."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from atomrl.draft_capture import (
    DraftCaptureError,
    DraftCaptureService,
    build_full_width_draft_loss_mask,
    resolve_qwen_capture_modules,
)
from atomrl.engine.training.fsdp_engine import FSDP2Engine
from atomrl.engine.training.packing import pack_sequences
from torch import nn
from torch.utils.checkpoint import checkpoint


class _ToyLayer(nn.Module):
    def __init__(self, offset: float, *, expose_aux: bool = False) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(offset))
        self.expose_aux = expose_aux

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
        result = hidden_states + self.offset
        return (result,)

    def aux_hidden_state(self, output: tuple[torch.Tensor]) -> torch.Tensor:
        if not self.expose_aux:
            return output[0]
        return output[0] + 100


class _InvalidAuxLayer(_ToyLayer):
    def aux_hidden_state(self, output):
        del output
        return ("not", "a", "tensor")


class _TupleOnlyLayer(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
        return (hidden_states + 1,)


class _TensorLayer(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 1


class _ToyBackbone(nn.Module):
    def __init__(self, *, checkpoint_layers: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(1.0, expose_aux=True), _ToyLayer(2.0)])
        self.norm = nn.LayerNorm(4)
        self.checkpoint_layers = checkpoint_layers

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if self.checkpoint_layers and torch.is_grad_enabled():
                hidden_states = checkpoint(
                    lambda value, current=layer: current(value)[0],
                    hidden_states,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states)[0]
        return self.norm(hidden_states)


class _ToyQwenForCausalLM(nn.Module):
    def __init__(self, *, checkpoint_layers: bool = False) -> None:
        super().__init__()
        self.model = _ToyBackbone(checkpoint_layers=checkpoint_layers)
        self.embed_tokens = nn.Embedding(32, 4)
        self.lm_head = nn.Linear(4, 32, bias=False)
        self.forward_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del position_ids, attention_mask, use_cache
        self.forward_calls += 1
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.model(hidden_states)
        return SimpleNamespace(logits=self.lm_head(hidden_states))


class _FP32WeightBF16OutputEmbedding(nn.Embedding):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(input_ids).bfloat16()


class _Wrapped(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module


def _packed_inputs():
    input_ids = torch.tensor([[0, 0, 2, 3, 4], [0, 5, 6, 7, 8]])
    attention_mask = (input_ids != 0).long()
    return input_ids, attention_mask, pack_sequences(input_ids, attention_mask)


def test_full_width_draft_mask_aligns_predictor_with_next_response_token() -> None:
    response_mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0]])

    result = build_full_width_draft_loss_mask(response_mask)

    assert result.tolist() == [[0, 0, 1, 1, 0], [0, 1, 1, 0, 0]]
    assert torch.equal(result[:, :-1], response_mask)


def test_resolver_handles_wrapped_qwen_structure() -> None:
    model = _ToyQwenForCausalLM()

    resolved = resolve_qwen_capture_modules(_Wrapped(_Wrapped(model)))

    assert list(resolved.layers) == list(model.model.layers)
    assert resolved.final_norm is model.model.norm
    assert resolved.embed_tokens is model.embed_tokens


def test_capture_is_detached_packed_and_uses_post_layer_semantics() -> None:
    _, _, packed = _packed_inputs()
    response_mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
    full_mask = build_full_width_draft_loss_mask(response_mask)
    model = _ToyQwenForCausalLM()
    service = DraftCaptureService(model, target_layer_ids=[0, 1], mask_token_id=31)

    with service.capture(packed, full_mask) as capture:
        model(
            input_ids=packed.input_ids,
            position_ids=packed.position_ids,
            attention_mask=None,
            use_cache=False,
        )

    batch = capture.batch
    assert batch is not None
    assert batch.packed_input_ids.tolist() == [[2, 3, 4, 5, 6, 7, 8]]
    assert batch.packed_position_ids.tolist() == [[0, 1, 2, 0, 1, 2, 3]]
    assert batch.cu_seqlens.tolist() == [0, 3, 7]
    assert batch.seq_lens.tolist() == [3, 4]
    assert batch.document_ids.tolist() == [[0, 0, 0, 1, 1, 1, 1]]
    assert batch.draft_loss_mask.tolist() == [[1, 1, 0, 1, 1, 1, 0]]
    assert batch.aux_hidden_states.shape == (1, 7, 8)
    assert batch.final_hidden_states.shape == (1, 7, 4)
    expected_embeddings = model.embed_tokens(batch.packed_input_ids).detach()
    torch.testing.assert_close(batch.token_embeddings, expected_embeddings)
    torch.testing.assert_close(batch.mask_embedding, model.embed_tokens.weight[31])
    assert batch.mask_embedding.data_ptr() != model.embed_tokens.weight[31].data_ptr()
    assert batch.token_embeddings.dtype == batch.mask_embedding.dtype
    assert not batch.aux_hidden_states.requires_grad
    assert batch.aux_hidden_states.grad_fn is None
    assert not batch.final_hidden_states.requires_grad
    tensor_devices = {
        getattr(batch, field.name).device
        for field in fields(batch)
        if isinstance(getattr(batch, field.name), torch.Tensor)
    }
    assert tensor_devices == {packed.input_ids.device}
    # Layer zero exposes a semantic residual different from its tuple output.
    embedded = model.embed_tokens(batch.packed_input_ids).detach()
    torch.testing.assert_close(batch.aux_hidden_states[..., :4], embedded + 101)


def test_mask_embedding_matches_mixed_precision_output_dtype_and_device() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    model.embed_tokens = _FP32WeightBF16OutputEmbedding(32, 4)
    model.model = model.model.bfloat16()
    service = DraftCaptureService(model, target_layer_ids=[0, 1], mask_token_id=31)

    with service.capture(packed, torch.ones(2, 5)) as capture:
        hidden = model.embed_tokens(packed.input_ids)
        hidden = model.model(hidden)

    assert model.embed_tokens.weight.dtype is torch.float32
    assert capture.batch is not None
    assert capture.batch.token_embeddings.dtype is torch.bfloat16
    assert capture.batch.mask_embedding.dtype is torch.bfloat16
    assert capture.batch.mask_embedding.device == capture.batch.token_embeddings.device


def test_callable_aux_hidden_state_must_return_tensor() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    model.model.layers[0] = _InvalidAuxLayer(1.0)
    service = DraftCaptureService(model, target_layer_ids=[0, 1])

    with (
        pytest.raises(DraftCaptureError, match="aux_hidden_state.*tensor"),
        service.capture(packed, torch.ones(2, 5)),
    ):
        model(
            input_ids=packed.input_ids,
            position_ids=packed.position_ids,
            attention_mask=None,
            use_cache=False,
        )

    assert service.active_hook_count == 0


def test_tuple_layer_output_without_extractor_is_rejected() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    model.model.layers[0] = _TupleOnlyLayer()
    service = DraftCaptureService(model, target_layer_ids=[0])

    with (
        pytest.raises(DraftCaptureError, match="tensor residual stream"),
        service.capture(packed, torch.ones(2, 5)),
    ):
        model(
            input_ids=packed.input_ids,
            position_ids=packed.position_ids,
            attention_mask=None,
            use_cache=False,
        )

    assert service.active_hook_count == 0


def test_direct_tensor_layer_output_is_accepted() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    model.model.layers[0] = _TensorLayer()
    service = DraftCaptureService(model, target_layer_ids=[0])

    with service.capture(packed, torch.ones(2, 5)) as capture:
        hidden = model.embed_tokens(packed.input_ids)
        hidden = model.model.layers[0](hidden)
        model.model.norm(hidden)

    assert capture.batch is not None


class _StackedResidualLayer(nn.Module):
    """ATOMRL_CONSISTENT layers emit torch.stack((hidden, residual))."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.stack((hidden_states + 1, hidden_states * 0 + 10), dim=0)

    @staticmethod
    def aux_hidden_state(output: torch.Tensor) -> torch.Tensor:
        # What ``enable_atom_forward`` installs on every layer it patches.
        return output[0] + output[1]


def test_consistent_stacked_layer_output_captures_hidden_plus_residual() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    model.model.layers[0] = _StackedResidualLayer()
    service = DraftCaptureService(model, target_layer_ids=[0])

    with service.capture(packed, torch.ones(2, 5)) as capture:
        embedded = model.embed_tokens(packed.input_ids)
        stacked = model.model.layers[0](embedded)
        model.model.norm(stacked[0] + stacked[1])

    assert capture.batch is not None
    assert capture.batch.aux_hidden_states.shape[-1] == embedded.shape[-1]
    torch.testing.assert_close(capture.batch.aux_hidden_states, embedded + 11)


def test_hook_registration_failure_cleans_up_partial_registration(
    monkeypatch,
) -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    service = DraftCaptureService(model, target_layer_ids=[0, 1])

    def fail_registration(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("registration failed")

    monkeypatch.setattr(
        model.model.layers[1], "register_forward_hook", fail_registration
    )

    with (
        pytest.raises(RuntimeError, match="registration failed"),
        service.capture(packed, torch.ones(2, 5)),
    ):
        pass

    assert service.active_hook_count == 0
    assert not model.model.layers[0]._forward_hooks


def test_duplicate_and_missing_layer_writes_are_rejected_and_hooks_removed() -> None:
    _, _, packed = _packed_inputs()
    full_mask = torch.ones(2, 5)
    model = _ToyQwenForCausalLM()
    service = DraftCaptureService(model, target_layer_ids=[0, 1])

    with (
        pytest.raises(DraftCaptureError, match="duplicate"),
        service.capture(packed, full_mask),
    ):
        hidden = model.embed_tokens(packed.input_ids)
        model.model.layers[0](hidden)
        model.model.layers[0](hidden)
    assert service.active_hook_count == 0

    with (
        pytest.raises(DraftCaptureError, match="missing"),
        service.capture(packed, full_mask),
    ):
        hidden = model.embed_tokens(packed.input_ids)
        model.model.layers[0](hidden)
        model.model.norm(hidden)
    assert service.active_hook_count == 0


def test_hooks_are_removed_before_non_reentrant_checkpoint_backward() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM(checkpoint_layers=True)
    service = DraftCaptureService(model, target_layer_ids=[0, 1])

    with service.capture(packed, torch.ones(2, 5)) as capture:
        output = model(
            input_ids=packed.input_ids,
            position_ids=packed.position_ids,
            attention_mask=None,
            use_cache=False,
        )

    assert capture.batch is not None
    assert service.active_hook_count == 0
    output.logits.sum().backward()
    assert service.active_hook_count == 0


def test_disabled_service_is_a_noop() -> None:
    _, _, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    service = DraftCaptureService(model, target_layer_ids=[0, 1], enabled=False)

    with service.capture(packed, torch.ones(2, 5)) as capture:
        model(
            input_ids=packed.input_ids,
            position_ids=packed.position_ids,
            attention_mask=None,
            use_cache=False,
        )

    assert capture.batch is None
    assert service.active_hook_count == 0


def test_dummy_microbatch_zeros_draft_loss_mask(monkeypatch) -> None:
    engine = FSDP2Engine.__new__(FSDP2Engine)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def force_two_microbatches(count, op=None):
        del op
        count.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", force_two_microbatches)
    data = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "response_mask": torch.ones(1, 2),
        "draft_loss_mask": torch.ones(1, 3),
        "max_token_len_per_gpu": 8,
    }

    microbatches = FSDP2Engine._prepare_micro_batches(engine, data)

    assert len(microbatches) == 2
    assert not microbatches[1]["response_mask"].any()
    assert not microbatches[1]["draft_loss_mask"].any()


def test_engine_disabled_capture_needs_no_draft_fields() -> None:
    input_ids, attention_mask, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    engine = FSDP2Engine.__new__(FSDP2Engine)
    engine.module = model
    engine.draft_capture_service = DraftCaptureService(
        model, target_layer_ids=[99], enabled=False
    )

    def loss_function(model_output, data):
        del data
        assert "draft_teacher_batch" not in model_output
        return -model_output["log_probs"].sum(), {}

    FSDP2Engine.forward_step(
        engine,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "_packed": packed,
            "_padded_seq_len": input_ids.shape[1],
        },
        loss_function,
        forward_only=False,
    )

    assert model.forward_calls == 1


def test_engine_captures_from_exactly_one_policy_forward() -> None:
    input_ids, attention_mask, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    engine = FSDP2Engine.__new__(FSDP2Engine)
    engine.module = model
    engine.draft_trainer = object()
    engine.draft_capture_service = DraftCaptureService(model, target_layer_ids=[0, 1])
    seen = {}

    def loss_function(model_output, data):
        del data
        seen.update(model_output)
        return -model_output["log_probs"].sum(), {}

    micro_batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "draft_loss_mask": torch.ones_like(input_ids),
        "_packed": packed,
        "_padded_seq_len": input_ids.shape[1],
    }
    loss, meta = FSDP2Engine.forward_step(
        engine, micro_batch, loss_function, forward_only=False
    )

    assert model.forward_calls == 1
    assert seen["draft_teacher_batch"].capture_id == 0
    assert "draft_teacher_batch" not in meta["model_output"]
    result = FSDP2Engine._postprocess_batch(engine, [meta])
    assert "draft_teacher_batch" not in result["model_output"]
    loss.backward()
    assert engine.draft_capture_service.active_hook_count == 0


def test_engine_forward_only_skips_enabled_draft_capture_without_loss_mask() -> None:
    input_ids, attention_mask, packed = _packed_inputs()
    model = _ToyQwenForCausalLM()
    engine = FSDP2Engine.__new__(FSDP2Engine)
    engine.module = model
    engine.draft_trainer = object()
    engine.draft_capture_service = DraftCaptureService(model, target_layer_ids=[0, 1])
    seen = {}

    def loss_function(model_output, data):
        del data
        seen.update(model_output)
        return torch.tensor(0.0), {}

    FSDP2Engine.forward_step(
        engine,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "_packed": packed,
            "_padded_seq_len": input_ids.shape[1],
        },
        loss_function,
        forward_only=True,
    )

    assert model.forward_calls == 1
    assert "draft_teacher_batch" not in seen
    assert engine.draft_capture_service.active_hook_count == 0
