# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3 GQA DSpark training model on CPU with toy dimensions."""

from __future__ import annotations

import inspect
from dataclasses import replace

import pytest
import torch
from atomrl.draft_capture import DSparkTeacherBatch
from atomrl.models import DSparkModel, Qwen3DSparkModel, dspark
from atomrl.models.dspark_hf_import import load_dspark_from_hf
from atomrl.models.qwen3_dspark import Qwen3DSparkAttention, _local_tensor
from safetensors.torch import save_file

HIDDEN = 32
VOCAB = 64
BLOCK = 3
TAPS = (1, 3)


def test_local_tensor_unwraps_fsdp2_view():
    local = torch.randn(3)

    class View:
        def to_local(self):
            return local

    assert _local_tensor(View()) is local
    assert _local_tensor(local) is local


def test_qwen38_yarn_rope_matches_transformers_reference():
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    rope_parameters = {
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "rope_theta": 10_000_000.0,
    }
    reference = Qwen3RotaryEmbedding(
        Qwen3Config(
            hidden_size=5120,
            num_attention_heads=32,
            head_dim=128,
            max_position_embeddings=262144,
            rope_parameters=rope_parameters,
        )
    )
    attention = Qwen3DSparkAttention(
        hidden_size=5120,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        max_position_embeddings=262144,
        rope_scaling=rope_parameters,
    )

    torch.testing.assert_close(attention.inv_freq, reference.inv_freq)
    assert attention.rope_attention_scaling == reference.attention_scaling


@pytest.fixture(autouse=True)
def _dense_attention(monkeypatch):
    monkeypatch.setattr(dspark, "_flex_kernel", lambda: None)
    torch.manual_seed(0)


def _tiny_model(**overrides) -> Qwen3DSparkModel:
    kwargs = {
        "hidden_dim": HIDDEN,
        "vocab_size": VOCAB,
        "num_heads": 4,
        "num_kv_heads": 2,
        "num_layers": 2,
        "target_layer_ids": TAPS,
        "block_size": BLOCK,
        "ffn_dim": 48,
        "head_dim": 8,
        "anchor_num": 3,
        "markov_rank": 8,
        "mask_token_id": VOCAB - 1,
        "max_position_embeddings": 128,
    }
    kwargs.update(overrides)
    return Qwen3DSparkModel(**kwargs)


def _teacher_batch(
    *,
    input_ids: torch.Tensor | None = None,
    documents: torch.Tensor | None = None,
) -> DSparkTeacherBatch:
    if input_ids is None:
        input_ids = torch.randint(0, VOCAB - 1, (1, 12))
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    total = input_ids.shape[1]
    if documents is None:
        documents = torch.zeros(1, total, dtype=torch.long)
    positions = torch.zeros_like(documents)
    seq_lens = []
    for doc in documents.unique():
        if doc >= 0:
            doc_len = int((documents == doc).sum())
            positions[documents == doc] = torch.arange(doc_len)
            seq_lens.append(doc_len)
    cu_seqlens = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0)], dtype=torch.int32)
    return DSparkTeacherBatch(
        capture_id=1,
        packed_input_ids=input_ids,
        packed_position_ids=positions,
        cu_seqlens=cu_seqlens,
        seq_lens=torch.tensor(seq_lens),
        document_ids=documents,
        draft_loss_mask=torch.ones(1, total),
        aux_hidden_states=torch.randn(1, total, len(TAPS) * HIDDEN),
        final_hidden_states=torch.randn(1, total, HIDDEN),
    )


def _shared_weights(*, requires_grad: bool = False):
    embed = torch.randn(VOCAB, HIDDEN, requires_grad=requires_grad)
    head = torch.randn(VOCAB, HIDDEN, requires_grad=requires_grad)
    return embed, head


def test_official_parameter_names_and_gqa_shapes():
    model = _tiny_model()
    params = dict(model.named_parameters())
    per_layer = {
        "self_attn.q_proj.weight": (4 * 8, HIDDEN),
        "self_attn.k_proj.weight": (2 * 8, HIDDEN),
        "self_attn.v_proj.weight": (2 * 8, HIDDEN),
        "self_attn.o_proj.weight": (HIDDEN, 4 * 8),
        "self_attn.q_norm.weight": (8,),
        "self_attn.k_norm.weight": (8,),
        "mlp.gate_proj.weight": (48, HIDDEN),
        "mlp.up_proj.weight": (48, HIDDEN),
        "mlp.down_proj.weight": (HIDDEN, 48),
        "input_layernorm.weight": (HIDDEN,),
        "post_attention_layernorm.weight": (HIDDEN,),
    }
    expected = {
        "fc.weight": (HIDDEN, len(TAPS) * HIDDEN),
        "hidden_norm.weight": (HIDDEN,),
        "norm.weight": (HIDDEN,),
        "markov_head.markov_w1.weight": (VOCAB, 8),
        "markov_head.markov_w2.weight": (VOCAB, 8),
        "confidence_head.proj.weight": (1, HIDDEN + 8),
        "confidence_head.proj.bias": (1,),
    }
    for layer in range(2):
        expected.update(
            {f"layers.{layer}.{name}": shape for name, shape in per_layer.items()}
        )

    assert {name: tuple(param.shape) for name, param in params.items()} == expected
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in params)


def test_q_and_k_are_normalized_before_rope(monkeypatch):
    attention = _tiny_model(num_layers=1).layers[0].self_attn
    draft = torch.randn(1, 3, HIDDEN)
    context = torch.randn(1, 5, HIDDEN)
    captured = []

    def capture(x, position_ids):
        captured.append((x.detach().clone(), position_ids.detach().clone()))
        return x

    monkeypatch.setattr(attention, "_apply_rope_by_position", capture)
    mask = torch.ones(1, 1, 3, 8, dtype=torch.bool)
    attention(
        draft_hidden=draft,
        context_hidden=context,
        draft_position_ids=torch.tensor([[5, 6, 7]]),
        context_position_ids=torch.arange(5).unsqueeze(0),
        attn_mask=mask,
    )

    expected_q = attention.q_norm(attention.q_proj(draft).view(1, 3, 4, 8)).transpose(
        1, 2
    )
    all_k = torch.cat([context, draft], dim=1)
    expected_k = attention.k_norm(attention.k_proj(all_k).view(1, 8, 2, 8)).transpose(
        1, 2
    )
    torch.testing.assert_close(captured[0][0], expected_q)
    torch.testing.assert_close(captured[1][0], expected_k)
    assert captured[1][0].shape[1] == 2


def test_gqa_keeps_kv_heads_compact_for_flex_attention():
    attention = _tiny_model(num_layers=1).layers[0].self_attn
    captured = {}

    def fake_flex(q, k, v, **kwargs):
        captured.update(q=q, k=k, v=v, kwargs=kwargs)
        return torch.zeros_like(q)

    attention(
        draft_hidden=torch.randn(1, 3, HIDDEN),
        context_hidden=torch.randn(1, 5, HIDDEN),
        draft_position_ids=torch.tensor([[5, 6, 7]]),
        context_position_ids=torch.arange(5).unsqueeze(0),
        block_mask=object(),
        flex_attention_fn=fake_flex,
    )

    assert captured["q"].shape == (1, 4, 3, 8)
    assert captured["k"].shape == captured["v"].shape == (1, 2, 8, 8)
    assert captured["kwargs"]["enable_gqa"] is True


def test_block_mask_resolves_cached_flex_kernel_when_callable_not_passed(
    monkeypatch,
):
    attention = _tiny_model(num_layers=1).layers[0].self_attn
    captured = {}

    def fake_flex(q, k, v, **kwargs):
        captured.update(kwargs)
        return torch.zeros_like(q)

    monkeypatch.setattr(dspark, "_flex_kernel", lambda: (object(), fake_flex))
    attention(
        draft_hidden=torch.randn(1, 3, HIDDEN),
        context_hidden=torch.randn(1, 5, HIDDEN),
        draft_position_ids=torch.tensor([[5, 6, 7]]),
        context_position_ids=torch.arange(5).unsqueeze(0),
        block_mask=object(),
    )

    assert captured["enable_gqa"] is True


def test_gqa_keeps_kv_heads_compact_for_sdpa(monkeypatch):
    attention = _tiny_model(num_layers=1).layers[0].self_attn
    captured = {}

    def fake_sdpa(q, k, v, **kwargs):
        captured.update(q=q, k=k, v=v, kwargs=kwargs)
        return torch.zeros_like(q)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", fake_sdpa)
    attention(
        draft_hidden=torch.randn(1, 3, HIDDEN),
        context_hidden=torch.randn(1, 5, HIDDEN),
        draft_position_ids=torch.tensor([[5, 6, 7]]),
        context_position_ids=torch.arange(5).unsqueeze(0),
        attn_mask=torch.ones(1, 1, 3, 8, dtype=torch.bool),
    )

    assert captured["q"].shape == (1, 4, 3, 8)
    assert captured["k"].shape == captured["v"].shape == (1, 2, 8, 8)
    assert captured["kwargs"]["enable_gqa"] is True


def test_rope_matches_independent_small_tensor_reference():
    attention = _tiny_model(num_layers=1, max_position_embeddings=4).layers[0].self_attn
    x = torch.arange(1, 1 + 2 * 1 * 2 * 8, dtype=torch.float32).view(2, 1, 2, 8)
    positions = torch.tensor([[0, 3], [5, 9]])

    actual = attention._apply_rope_by_position(x, positions)

    expected = torch.empty_like(x)
    for batch in range(2):
        for token in range(2):
            for dim in range(4):
                theta = positions[batch, token] / (1_000_000.0 ** (2 * dim / 8))
                cosine = torch.cos(theta.float())
                sine = torch.sin(theta.float())
                first = x[batch, 0, token, dim]
                second = x[batch, 0, token, dim + 4]
                expected[batch, 0, token, dim] = first * cosine - second * sine
                expected[batch, 0, token, dim + 4] = second * cosine + first * sine
    torch.testing.assert_close(actual, expected)


def test_fully_masked_sdpa_rows_are_finite_and_zero():
    attention = _tiny_model(num_layers=1).layers[0].self_attn

    output = attention(
        draft_hidden=torch.randn(1, 3, HIDDEN),
        context_hidden=torch.randn(1, 5, HIDDEN),
        draft_position_ids=torch.tensor([[5, 6, 7]]),
        context_position_ids=torch.arange(5).unsqueeze(0),
        attn_mask=torch.zeros(1, 1, 3, 8, dtype=torch.bool),
    )

    assert torch.isfinite(output).all()
    assert torch.equal(output, torch.zeros_like(output))


def test_official_defaults_and_attention_shapes_without_full_allocation():
    signature = inspect.signature(Qwen3DSparkModel)
    assert signature.parameters["anchor_num"].default == 32
    with torch.device("meta"):
        attention = (
            _tiny_model(
                hidden_dim=4096,
                num_heads=32,
                num_kv_heads=8,
                head_dim=128,
                num_layers=1,
                ffn_dim=8,
                markov_rank=0,
                enable_confidence_head=False,
            )
            .layers[0]
            .self_attn
        )
    assert attention.q_proj.weight.shape == (4096, 4096)
    assert (
        attention.k_proj.weight.shape
        == attention.v_proj.weight.shape
        == (
            1024,
            4096,
        )
    )


def test_document_and_block_mask_boundaries():
    model = _tiny_model()
    anchors = torch.tensor([[2, 6]])
    keep = torch.tensor([[True, True]])
    starts = torch.tensor([[0, 5]])
    mask = model._build_dual_source_mask(
        anchors, keep, ctx_len=10, context_start=starts
    )

    first = mask[0, 0, 0]
    second = mask[0, 0, BLOCK]
    assert first[:10].tolist() == [True, True] + [False] * 8
    assert second[:10].tolist() == [False] * 5 + [True] + [False] * 4
    assert first[10 : 10 + BLOCK].all()
    assert not first[10 + BLOCK :].any()
    assert second[10 + BLOCK : 10 + 2 * BLOCK].all()
    assert not second[10 : 10 + BLOCK].any()


def test_supplied_position_ids_preserve_values_and_document_boundaries():
    model = _tiny_model()
    input_ids = torch.randint(0, VOCAB - 1, (1, 10))
    documents = torch.tensor([[0] * 5 + [1] * 5])
    position_ids = torch.tensor([[40, 41, 42, 43, 44, 90, 91, 92, 93, 94]])

    metadata = model.prepare_loss_metadata(
        input_ids,
        torch.ones_like(input_ids),
        4.0,
        anchors=torch.tensor([[6]]),
        block_keep_mask=torch.tensor([[True]]),
        document_ids=documents,
        position_ids=position_ids,
    )

    assert torch.equal(metadata["position_ids"], position_ids)
    assert metadata["context_start"].tolist() == [[5]]


def test_supplied_position_ids_reject_shape_mismatch():
    model = _tiny_model()
    input_ids = torch.randint(0, VOCAB - 1, (1, 10))

    with pytest.raises(ValueError, match="position_ids must match input_ids"):
        model.prepare_loss_metadata(
            input_ids,
            torch.ones_like(input_ids),
            4.0,
            document_ids=torch.zeros_like(input_ids),
            position_ids=torch.zeros(1, 9, dtype=torch.long),
        )


def test_teacher_packed_position_ids_reach_qwen_rope(monkeypatch):
    model = _tiny_model(num_layers=1, anchor_num=1)
    batch = _teacher_batch()
    positions = torch.arange(100, 112).unsqueeze(0)
    loss_mask = torch.zeros_like(batch.draft_loss_mask)
    loss_mask[0, 2] = 1
    batch = replace(
        batch,
        packed_position_ids=positions,
        draft_loss_mask=loss_mask,
    )
    seen = []
    attention = model.layers[0].self_attn
    original = attention._apply_rope_by_position

    def capture(x, position_ids):
        seen.append(position_ids.detach().clone())
        return original(x, position_ids)

    monkeypatch.setattr(attention, "_apply_rope_by_position", capture)
    embed, head = _shared_weights()
    model(batch, embed_weight=embed, lm_head_weight=head)

    assert seen[0].tolist() == [[102, 103, 104]]
    assert seen[1].tolist() == [
        [*range(100, 112), 102, 103, 104],
    ]


def test_prebuilt_metadata_is_copied_and_uses_teacher_positions(monkeypatch):
    model = _tiny_model(num_layers=1)
    batch = _teacher_batch()
    positions = torch.arange(200, 212).unsqueeze(0)
    batch = replace(batch, packed_position_ids=positions)
    metadata = model.prepare_loss_metadata(
        batch.packed_input_ids,
        batch.draft_loss_mask,
        4.0,
        anchors=torch.tensor([[2]]),
        block_keep_mask=torch.tensor([[True]]),
        document_ids=batch.document_ids,
    )
    original_metadata = dict(metadata)
    seen = []
    attention = model.layers[0].self_attn
    original_rope = attention._apply_rope_by_position

    def capture(x, position_ids):
        seen.append(position_ids.detach().clone())
        return original_rope(x, position_ids)

    monkeypatch.setattr(attention, "_apply_rope_by_position", capture)
    embed, head = _shared_weights()
    model(
        batch,
        embed_weight=embed,
        lm_head_weight=head,
        loss_metadata=metadata,
    )

    assert seen[0].tolist() == [[202, 203, 204]]
    assert torch.equal(metadata["position_ids"], original_metadata["position_ids"])


def test_prebuilt_metadata_rebuilds_every_derived_value(monkeypatch):
    model = _tiny_model()
    documents = torch.tensor([[0] * 5 + [1] * 5])
    batch = _teacher_batch(
        input_ids=torch.randint(0, VOCAB - 1, (1, 10)),
        documents=documents,
    )
    metadata = model.prepare_loss_metadata(
        batch.packed_input_ids,
        batch.draft_loss_mask,
        4.0,
        anchors=torch.tensor([[6]]),
        block_keep_mask=torch.tensor([[True]]),
    )
    metadata.update(
        context_start=torch.tensor([[0]]),
        position_ids=torch.full((1, 10), -123),
        eval_mask=torch.zeros(1, 1, BLOCK),
        decay_weight_mask=torch.zeros(1, 1, BLOCK),
        local_den=torch.tensor(999.0),
    )
    captured = {}

    def capture_forward(_self, **kwargs):
        captured.update(kwargs["loss_metadata"])
        return {"total_loss": torch.tensor(0.0)}

    monkeypatch.setattr(DSparkModel, "forward", capture_forward)
    embed, head = _shared_weights()
    model(
        batch,
        embed_weight=embed,
        lm_head_weight=head,
        loss_metadata=metadata,
    )

    expected = model.prepare_loss_metadata(
        batch.packed_input_ids,
        batch.draft_loss_mask,
        4.0,
        anchors=metadata["anchors"],
        block_keep_mask=metadata["block_keep_mask"],
        document_ids=batch.document_ids,
        position_ids=batch.packed_position_ids,
    )
    assert captured.keys() == expected.keys()
    for name in expected:
        assert torch.equal(captured[name], expected[name]), name


def test_leading_and_trailing_negative_documents_rebuild_boundaries():
    model = _tiny_model()
    input_ids = torch.randint(0, VOCAB - 1, (1, 8))
    documents = torch.tensor([[-1, -1, 0, 0, 1, 1, -1, -1]])
    position_ids = torch.tensor([[70, 71, 10, 11, 30, 31, 90, 91]])

    metadata = model.prepare_loss_metadata(
        input_ids,
        torch.ones_like(input_ids),
        4.0,
        anchors=torch.tensor([[2, 4, 5]]),
        block_keep_mask=torch.tensor([[True, True, True]]),
        document_ids=documents,
        position_ids=position_ids,
    )

    assert metadata["context_start"].tolist() == [[2, 4, 4]]
    assert metadata["eval_mask"].tolist() == [[[1, 0, 0], [1, 0, 0], [0, 0, 0]]]
    assert torch.equal(metadata["position_ids"], position_ids)


def test_prebuilt_metadata_path_has_no_gpu_scalar_validation():
    source = inspect.getsource(Qwen3DSparkModel.forward)

    assert ".item(" not in source
    assert ".any(" not in source
    assert "torch.equal" not in source


def test_qwen_packed_forward_uses_validated_global_denominator(monkeypatch):
    model = _tiny_model()
    batch = _teacher_batch()
    metadata = model.prepare_loss_metadata(
        batch.packed_input_ids,
        batch.draft_loss_mask,
        4.0,
    )
    embed, head = _shared_weights()

    captured = {}

    def capture_forward(_self, **kwargs):
        captured.update(kwargs)
        return {"total_loss": torch.tensor(0.0)}

    monkeypatch.setattr(DSparkModel, "forward", capture_forward)
    denominator = torch.tensor(17.0)
    model(
        batch,
        embed_weight=embed,
        lm_head_weight=head,
        loss_metadata=metadata,
        global_denominator=denominator,
    )

    assert captured["global_denominator"] is denominator


def test_teacher_batch_forward_has_finite_objective_and_private_gradients():
    model = _tiny_model()
    embed, head = _shared_weights()
    batch = _teacher_batch()
    metadata = model.prepare_loss_metadata(
        batch.packed_input_ids,
        batch.draft_loss_mask,
        4.0,
        anchors=torch.tensor([[1, 6]]),
        block_keep_mask=torch.tensor([[True, True]]),
        document_ids=batch.document_ids,
    )

    result = model(
        batch,
        embed_weight=embed,
        lm_head_weight=head,
        loss_metadata=metadata,
    )
    assert all(
        torch.isfinite(result[name])
        for name in ("total_loss", "ce_loss", "tv_loss", "conf_loss")
    )
    result["total_loss"].backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_shared_embedding_and_lm_head_are_detached():
    model = _tiny_model()
    embed, head = _shared_weights(requires_grad=True)
    batch = _teacher_batch()

    model(batch, embed_weight=embed, lm_head_weight=head)["total_loss"].backward()

    assert embed.grad is None
    assert head.grad is None
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_online_forward_uses_captured_embeddings_without_full_embedding():
    model = _tiny_model()
    embed, head = _shared_weights()
    batch = _teacher_batch()
    batch = replace(
        batch,
        token_embeddings=torch.nn.functional.embedding(
            batch.packed_input_ids, embed
        ).detach(),
        mask_embedding=embed[VOCAB - 1].detach().clone(),
    )

    result = model(batch, lm_head_weight=head)
    result["total_loss"].backward()

    assert torch.isfinite(result["total_loss"])
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_packed_document_matches_same_document_alone():
    model = _tiny_model(loss_denominator="count")
    embed, head = _shared_weights()
    ids = torch.randint(0, VOCAB - 1, (1, 10))
    packed = _teacher_batch(
        input_ids=ids,
        documents=torch.tensor([[0] * 5 + [1] * 5]),
    )
    packed_meta = model.prepare_loss_metadata(
        ids,
        packed.draft_loss_mask,
        4.0,
        anchors=torch.tensor([[6]]),
        block_keep_mask=torch.tensor([[True]]),
        document_ids=packed.document_ids,
    )
    alone = replace(
        packed,
        packed_input_ids=ids[:, 5:],
        packed_position_ids=packed.packed_position_ids[:, 5:],
        document_ids=torch.zeros(1, 5, dtype=torch.long),
        draft_loss_mask=packed.draft_loss_mask[:, 5:],
        aux_hidden_states=packed.aux_hidden_states[:, 5:],
        final_hidden_states=packed.final_hidden_states[:, 5:],
        cu_seqlens=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens=torch.tensor([5]),
    )
    alone_meta = model.prepare_loss_metadata(
        alone.packed_input_ids,
        alone.draft_loss_mask,
        4.0,
        anchors=torch.tensor([[1]]),
        block_keep_mask=torch.tensor([[True]]),
        document_ids=alone.document_ids,
    )

    with torch.no_grad():
        actual = model(
            packed,
            embed_weight=embed,
            lm_head_weight=head,
            loss_metadata=packed_meta,
        )
        expected = model(
            alone,
            embed_weight=embed,
            lm_head_weight=head,
            loss_metadata=alone_meta,
        )
    torch.testing.assert_close(actual, expected)


def test_official_checkpoint_import_is_identity_and_drops_shared_weights(tmp_path):
    source = _tiny_model()
    tensors = {
        name: parameter.detach().clone()
        for name, parameter in source.named_parameters()
    }
    tensors["embed_tokens.weight"] = torch.randn(VOCAB, HIDDEN)
    tensors["lm_head.weight"] = torch.randn(VOCAB, HIDDEN)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    target = _tiny_model()

    loaded = load_dspark_from_hf(target, str(tmp_path))

    assert loaded == len(list(source.named_parameters()))
    for name, expected in source.named_parameters():
        assert torch.equal(dict(target.named_parameters())[name], expected), name
    assert torch.equal(
        target.confidence_head.proj.bias, source.confidence_head.proj.bias
    )


@pytest.mark.parametrize("failure", ["missing", "unexpected", "shape"])
def test_official_checkpoint_import_keeps_strict_coverage(tmp_path, failure):
    model = _tiny_model()
    tensors = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    if failure == "missing":
        tensors.pop("layers.0.self_attn.q_norm.weight")
    elif failure == "unexpected":
        tensors["layers.0.self_attn.extra.weight"] = torch.ones(1)
    else:
        tensors["layers.0.self_attn.k_proj.weight"] = torch.ones(1, HIDDEN)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    with pytest.raises(RuntimeError):
        load_dspark_from_hf(_tiny_model(), str(tmp_path))


def test_label_gate_uses_predictor_indexed_loss_mask():
    # ``loss_mask[t] == 1`` means token ``t + 1`` is a response token, so with
    # response tokens 3..7 the mask is 1 on predictors 2..6. Anchor 2 predicts
    # tokens 3..5; the final response token 7 is labelled by slot 4 of anchor 6.
    model = _tiny_model(block_size=3, anchor_num=1)
    input_ids = torch.arange(10).unsqueeze(0)
    loss_mask = torch.zeros(1, 10)
    loss_mask[0, 2:7] = 1.0
    metadata = model.prepare_loss_metadata(
        input_ids,
        loss_mask,
        4.0,
        anchors=torch.tensor([[6]]),
        block_keep_mask=torch.tensor([[True]]),
    )
    # Anchor 6 labels tokens 7, 8, 9. Only token 7 is a response token.
    assert metadata["eval_mask"][0, 0].tolist() == [1.0, 0.0, 0.0]


def test_attention_inv_freq_stays_fp32_after_bf16_cast():
    attention = Qwen3DSparkAttention(
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=128,
    )
    expected = attention.inv_freq.clone()
    attention.to(dtype=torch.bfloat16)
    assert attention.inv_freq.dtype == torch.float32
    assert torch.equal(attention.inv_freq, expected)
