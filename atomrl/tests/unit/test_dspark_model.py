# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSparkModel on CPU, at toy size, through its dense-mask attention path."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from atomrl.models import DSparkModel, dspark

HIDDEN = 32
VOCAB = 64
BLOCK = 3
TARGET_LAYERS = 2


@pytest.fixture(autouse=True)
def _dense_attention(monkeypatch):
    # The compiled flex_attention kernel needs a compiler toolchain; the dense
    # mask expresses the same visibility and runs anywhere.
    monkeypatch.setattr(dspark, "_flex_kernel", lambda: None)
    torch.manual_seed(0)


def _tiny_model(**overrides) -> DSparkModel:
    kwargs = {
        "hidden_dim": HIDDEN,
        "vocab_size": VOCAB,
        "num_heads": 4,
        "num_kv_heads": 4,
        "num_layers": 2,
        "num_target_layers": TARGET_LAYERS,
        "block_size": BLOCK,
        "ffn_dim": 64,
        "anchor_num": 4,
        "markov_rank": 8,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "mask_token_id": VOCAB - 1,
        "q_lora_rank": 16,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
    }
    kwargs.update(overrides)
    return DSparkModel(**kwargs)


def _batch(batch_size: int = 2, seq_len: int = 16, valid_len: int | None = None):
    embed_weight = torch.randn(VOCAB, HIDDEN)
    input_ids = torch.randint(0, VOCAB - 1, (batch_size, seq_len))
    loss_mask = torch.ones(batch_size, seq_len)
    if valid_len is not None:
        loss_mask[:, valid_len:] = 0
    return {
        "input_ids": input_ids,
        "token_embeds": embed_weight[input_ids],
        "aux_hidden_states": torch.randn(batch_size, seq_len, HIDDEN * TARGET_LAYERS),
        "teacher_lm_head_weight": torch.randn(VOCAB, HIDDEN),
        "embed_weight": embed_weight,
        "loss_mask": loss_mask,
        "target_hidden_states": torch.randn(batch_size, seq_len, HIDDEN),
    }


def test_forward_returns_finite_loss_and_backward_reaches_all_params():
    model = _tiny_model()

    out = model(**_batch())

    assert out["total_loss"].ndim == 0
    assert torch.isfinite(out["total_loss"])
    for name in ("ce_loss", "tv_loss", "conf_loss"):
        assert torch.isfinite(out[name]), name
        assert out[name] > 0, name
    assert len(out["losses"]) == len(out["accuracies"]) == BLOCK

    out["total_loss"].backward()
    without_grad = [
        name
        for name, param in model.named_parameters()
        if param.grad is None or not torch.isfinite(param.grad).all()
    ]
    assert without_grad == []
    untouched = [
        name
        for name, param in model.named_parameters()
        if not param.grad.abs().sum() > 0
    ]
    assert untouched == []


def test_total_loss_is_the_weighted_sum_of_its_components():
    model = _tiny_model()
    batch = _batch()

    torch.manual_seed(1)
    out = model(**batch, ce_alpha=0.1, l1_alpha=0.9, conf_alpha=1.0)

    expected = 0.1 * out["ce_loss"] + 0.9 * out["tv_loss"] + 1.0 * out["conf_loss"]
    assert out["total_loss"].item() == pytest.approx(expected.item(), rel=1e-4)


def _loss_values(out) -> list[torch.Tensor]:
    scalars = [out[key] for key in ("total_loss", "ce_loss", "tv_loss", "conf_loss")]
    return [*scalars, *out["losses"], *out["accuracies"]]


def test_prebuilt_loss_metadata_gives_the_same_loss():
    model = _tiny_model()
    batch = _batch(valid_len=12)

    torch.manual_seed(3)
    inline = model(**batch, decay_gamma=4.0)
    torch.manual_seed(3)
    metadata = model.prepare_loss_metadata(
        batch["input_ids"], batch["loss_mask"], decay_gamma=4.0
    )
    prebuilt = model(**batch, decay_gamma=4.0, loss_metadata=metadata)

    for left, right in zip(_loss_values(inline), _loss_values(prebuilt), strict=True):
        assert torch.equal(left, right)


def test_a_given_denominator_replaces_the_all_reduce():
    model = _tiny_model()
    batch = _batch()
    metadata = model.prepare_loss_metadata(
        batch["input_ids"], batch["loss_mask"], decay_gamma=4.0
    )
    local_den = metadata["local_den"]

    own = model(**batch, loss_metadata=metadata)
    pooled = model(**batch, loss_metadata=metadata, global_denominator=local_den * 4)

    # The denominator scales the loss and nothing else; the logged components
    # stay local means.
    torch.testing.assert_close(
        pooled["total_loss"] * (local_den * 4 + 1e-6),
        own["total_loss"] * (local_den + 1e-6),
    )
    assert torch.equal(pooled["ce_loss"], own["ce_loss"])


def test_markov_and_confidence_heads_are_optional():
    bare = _tiny_model(markov_rank=0, enable_confidence_head=False)
    assert bare.markov_head is None
    assert bare.confidence_head is None

    out = bare(**_batch())

    assert torch.isfinite(out["total_loss"])
    assert out["conf_loss"] == 0

    full = _tiny_model()
    assert full.markov_head is not None
    assert full.confidence_head is not None
    # The confidence head reads the Markov features alongside the hidden state.
    assert full.confidence_head.proj.in_features == HIDDEN + 8
    assert torch.isfinite(full(**_batch())["total_loss"])


def test_confidence_head_can_ignore_markov_features():
    model = _tiny_model(confidence_head_with_markov=False)

    assert model.confidence_head.proj.in_features == HIDDEN
    assert torch.isfinite(model(**_batch())["total_loss"])


def test_model_has_no_frozen_parameters():
    model = _tiny_model()

    assert [n for n, p in model.named_parameters() if not p.requires_grad] == []
    # The teacher's embedding and LM head are passed to forward, never owned.
    assert not any("embed" in name for name, _ in model.named_parameters())
    assert not any("lm_head" in name for name, _ in model.named_parameters())


def test_rows_with_fewer_valid_positions_than_anchors_keep_the_loss_finite():
    model = _tiny_model(anchor_num=8)
    # Two supervised positions leave six of the eight anchor slots unused.
    batch = _batch(valid_len=2)

    out = model(**batch)
    out["total_loss"].backward()

    assert torch.isfinite(out["total_loss"])
    assert all(
        torch.isfinite(param.grad).all()
        for param in model.parameters()
        if param.grad is not None
    )


def test_sequence_shorter_than_a_block_contributes_no_loss():
    model = _tiny_model()

    out = model(**_batch(seq_len=BLOCK))

    assert out["total_loss"] == 0


def test_dense_mask_visibility_rules():
    model = _tiny_model()
    ctx_len = 6
    anchors = torch.tensor([[2, 4, 0]])
    keep = torch.tensor([[True, True, False]])

    mask = model._build_dual_source_mask(anchors, keep, ctx_len)

    assert mask.shape == (1, 1, 3 * BLOCK, ctx_len + 3 * BLOCK)
    mask = mask[0, 0]
    for query in range(3 * BLOCK):
        block = query // BLOCK
        row = mask[query]
        if not keep[0, block]:
            assert not row.any(), f"dropped block {block} must see nothing"
            continue
        # Context strictly before the block's anchor.
        expected_context = torch.arange(ctx_len) < anchors[0, block]
        assert torch.equal(row[:ctx_len], expected_context)
        # Its own block in both directions, and no other block.
        draft = row[ctx_len:].view(3, BLOCK)
        assert draft[block].all()
        assert not draft[[b for b in range(3) if b != block]].any()


def test_anchors_are_sampled_from_supervised_positions_only():
    model = _tiny_model(anchor_num=4)
    seq_len = 16
    loss_mask = torch.zeros(1, seq_len)
    loss_mask[0, 5:9] = 1

    anchors, keep = model._sample_anchors(seq_len, loss_mask, 4)

    assert keep.tolist() == [[True, True, True, True]]
    assert anchors.tolist() == [[5, 6, 7, 8]]

    anchors, keep = model._sample_anchors(seq_len, loss_mask, 6)
    assert keep.tolist() == [[True, True, True, True, False, False]]
    assert anchors[0, :4].tolist() == [5, 6, 7, 8]


_real_flex_kernel = dspark._flex_kernel


@pytest.fixture
def fresh_flex_kernel():
    """The real kernel lookup, with nothing remembered from an earlier call."""
    _real_flex_kernel.cache_clear()
    yield _real_flex_kernel
    _real_flex_kernel.cache_clear()


def test_importing_the_models_package_does_not_load_the_compiler():
    """Eagle3 and DFlash users import this package too; they never compile."""
    probe = (
        "import sys, atomrl.models; "
        "print(sorted(m for m in ('torch._dynamo', 'torch._inductor') "
        "if m in sys.modules))"
    )
    # The child must import the checkout under test, not another install.
    checkout = str(Path(dspark.__file__).resolve().parents[2])
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
        env={**os.environ, "PYTHONPATH": checkout},
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_flex_kernel_is_unavailable_where_torch_cannot_compile(
    monkeypatch, fresh_flex_kernel
):
    def unsupported(fn):
        raise RuntimeError("torch.compile is not supported on this platform")

    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setattr(torch, "compile", unsupported)

    assert fresh_flex_kernel() is None


@pytest.mark.parametrize("switch", ["TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE"])
def test_flex_kernel_is_unavailable_when_compilation_is_switched_off(
    monkeypatch, fresh_flex_kernel, switch
):
    """Uncompiled flex_attention costs more than the dense path it replaces."""

    def compiled(fn):
        raise AssertionError(f"must not compile with {switch}=1")

    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setenv(switch, "1")
    monkeypatch.setattr(torch, "compile", compiled)

    assert fresh_flex_kernel() is None


def test_flex_block_mask_expresses_the_same_visibility_as_the_dense_mask(
    monkeypatch, fresh_flex_kernel
):
    # Only the block mask is built here; nothing is compiled or run through the
    # kernel, so this must not depend on whether compilation is switched off.
    monkeypatch.undo()
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    if fresh_flex_kernel() is None:
        pytest.skip("this torch build has no flex_attention")
    model = _tiny_model()
    ctx_len = 6
    anchors = torch.tensor([[2, 4, 0], [1, 3, 5]])
    keep = torch.tensor([[True, True, False], [True, True, True]])
    draft_len = 3 * BLOCK

    block_mask, keep_rows = model._build_dual_source_block_mask(anchors, keep, ctx_len)

    q_idx = torch.arange(draft_len).view(-1, 1)
    kv_idx = torch.arange(ctx_len + draft_len).view(1, -1)
    visible = torch.stack(
        [
            block_mask.mask_mod(torch.tensor(b), torch.tensor(0), q_idx, kv_idx)
            for b in range(2)
        ]
    ).unsqueeze(1)
    # Dropped blocks stay visible to the kernel and are zeroed afterwards.
    assert keep_rows.shape == (2, 1, draft_len, 1)
    dense = model._build_dual_source_mask(anchors, keep, ctx_len)
    assert torch.equal(visible & keep_rows, dense)
    assert visible[0, 0, 2 * BLOCK :, ctx_len + 2 * BLOCK :].all()


@pytest.mark.parametrize("causal", [False, True])
def test_packed_mask_respects_documents_and_block_causality(monkeypatch, causal):
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    # Test the real mask construction without compiling an attention kernel.
    monkeypatch.setattr(dspark, "_flex_kernel", lambda: (flex.create_block_mask, None))
    model = _tiny_model(block_causal=causal)
    anchors = torch.tensor([[2, 6, 0]])
    starts = torch.tensor([[0, 4, 0]])
    keep = torch.tensor([[True, True, False]])
    ctx_len, draft_len = 8, anchors.numel() * BLOCK
    expected = torch.zeros(1, 1, draft_len, ctx_len + draft_len, dtype=torch.bool)
    for block, (start, end) in enumerate([(0, 2), (4, 6)]):
        for slot in range(BLOCK):
            query = block * BLOCK + slot
            expected[0, 0, query, start:end] = True
            draft_start = ctx_len + block * BLOCK
            expected[
                0, 0, query, draft_start : draft_start + (slot + 1 if causal else BLOCK)
            ] = True

    dense = model._build_dual_source_mask(anchors, keep, ctx_len, starts)
    block_mask, keep_rows = model._build_dual_source_block_mask(
        anchors, keep, ctx_len, starts
    )
    visible = block_mask.mask_mod(
        torch.tensor(0),
        torch.tensor(0),
        torch.arange(draft_len).view(-1, 1),
        torch.arange(ctx_len + draft_len).view(1, -1),
    )
    assert torch.equal(dense, expected)
    assert torch.equal(visible & keep_rows, expected)
    # A dropped query retains its own diagonal in flex, then is zeroed.
    assert visible[:, ctx_len:].diag().all()


def _pack_metadata(model, batch, documents, anchors, decay_gamma=4.0):
    anchors = torch.tensor([anchors])
    return model.prepare_loss_metadata(
        batch["input_ids"],
        batch["loss_mask"],
        decay_gamma,
        anchors=anchors,
        block_keep_mask=anchors >= 0,
        document_ids=torch.tensor([documents]),
    )


def test_packed_forward_matches_scoring_the_same_document_alone():
    model = _tiny_model(block_causal=True, loss_denominator="count")
    batch = _batch(batch_size=1, seq_len=12)
    docs = [0] * 5 + [1] * 5 + [-1] * 2
    packed = _pack_metadata(model, batch, docs, [6])
    assert packed["position_ids"].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]]
    assert packed["context_start"].tolist() == [[5]]

    separate = {
        name: (
            tensor[:, 5:10]
            if name
            in {
                "input_ids",
                "token_embeds",
                "aux_hidden_states",
                "loss_mask",
                "target_hidden_states",
            }
            else tensor
        )
        for name, tensor in batch.items()
    }
    alone = _pack_metadata(model, separate, [0] * 5, [1])
    with torch.no_grad():
        packed_result = model(**batch, loss_metadata=packed)
        alone_result = model(**separate, loss_metadata=alone)
    torch.testing.assert_close(packed_result, alone_result)


def test_pack_loss_uses_scored_positions_without_cross_rank_pooling(monkeypatch):
    model = _tiny_model(block_causal=True, loss_denominator="count")
    batch = _batch(batch_size=1, seq_len=12)
    docs = [0] * 5 + [1] * 5 + [-1] * 2
    batch["loss_mask"][0, 3] = 0  # an interruption stops the scored prefix
    gamma = 2.0
    metadata = _pack_metadata(model, batch, docs, [1, 4, 6, 9, 10, -1], gamma)
    assert metadata["eval_mask"].tolist() == [
        [[1, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    ]
    assert metadata["local_den"].item() == 4  # only two anchors have scores
    assert metadata["decay_weight_mask"].sum() < metadata["local_den"]
    monkeypatch.setattr(dspark.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dspark.dist, "get_world_size", lambda: 4)

    def reject_all_reduce(*args, **kwargs):
        pytest.fail("packed forward must not pool its denominator across ranks")

    monkeypatch.setattr(dspark.dist, "all_reduce", reject_all_reduce)
    out = model(
        **batch, loss_metadata=metadata, ce_alpha=1.0, l1_alpha=0.0, conf_alpha=0.0
    )
    decay = torch.exp(-torch.arange(BLOCK) / gamma)
    expected = (out["position_ce_sums"] * decay).sum() / (4.0 + 1e-6)
    torch.testing.assert_close(out["total_loss"], expected)
    torch.testing.assert_close(out["position_counts"], torch.tensor([2.0, 1.0, 1.0]))
    assert out["block_count"].item() == 2


def test_teacher_argmax_ce_keeps_dataset_markov_history():
    model = _tiny_model(ce_label="teacher_argmax")
    batch = _batch(batch_size=1, seq_len=8)
    batch["input_ids"][0, :4] = torch.tensor([8, 9, 10, 11])
    batch["token_embeds"] = batch["embed_weight"][batch["input_ids"]]
    head = batch["teacher_lm_head_weight"].zero_()
    head[1:4, :3] = torch.eye(3)
    target_hidden = batch["target_hidden_states"].zero_()
    target_hidden[0, :3, :3] = torch.eye(3) * 4
    metadata = _pack_metadata(model, batch, [0] * 8, [0], decay_gamma=0.0)
    calls = {}

    def capture_norm(_module, _args, hidden):
        calls["hidden"] = hidden

    def capture_markov(_module, args, bias):
        calls["prev"], calls["bias"] = args[0], bias

    with torch.no_grad():
        h1 = model.norm.register_forward_hook(capture_norm)
        h2 = model.markov_head.register_forward_hook(capture_markov)
        try:
            result = model(
                **batch, l1_alpha=0.0, conf_alpha=0.0, loss_metadata=metadata
            )
        finally:
            h1.remove()
            h2.remove()

    assert calls["prev"].tolist() == [[[8, 9, 10]]]
    logits = calls["hidden"][0] @ head.T + calls["bias"][0, 0]
    labels = torch.tensor([1, 2, 3])
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    torch.testing.assert_close(result["position_ce_sums"], ce)
    torch.testing.assert_close(
        result["position_correct"], (logits.argmax(dim=-1) == labels).float()
    )
    batch["target_hidden_states"] = None
    with pytest.raises(ValueError, match="teacher-argmax CE labels"):
        model(**batch, l1_alpha=0.0, conf_alpha=0.0, loss_metadata=metadata)


def test_packed_loss_chunks_recompute_and_match_outputs_and_gradients(monkeypatch):
    options = {
        "block_causal": True,
        "ce_label": "teacher_argmax",
        "loss_denominator": "count",
    }
    whole = _tiny_model(**options)
    chunked = _tiny_model(**options, loss_chunk_anchors=2)
    chunked.load_state_dict(whole.state_dict())
    batch = _batch(batch_size=1, seq_len=14)
    metadata = _pack_metadata(whole, batch, [0] * 6 + [1] * 7 + [-1], [1, 3, 5, 6, 10])
    seen = []
    original = chunked._anchor_loss_terms

    def record_chunks(hidden, *args):
        seen.append(hidden.shape[1])
        return original(hidden, *args)

    monkeypatch.setattr(chunked, "_anchor_loss_terms", record_chunks)
    expected = whole(**batch, loss_metadata=metadata)
    actual = chunked(**batch, loss_metadata=metadata)
    assert seen == [2, 2, 1]
    torch.testing.assert_close(actual, expected)
    expected["total_loss"].backward()
    actual["total_loss"].backward()
    assert seen == [2, 2, 1, 1, 2, 2]
    for p1, p2 in zip(whole.parameters(), chunked.parameters(), strict=True):
        torch.testing.assert_close(p1.grad, p2.grad)
    with torch.no_grad():
        torch.testing.assert_close(chunked(**batch, loss_metadata=metadata), expected)


def test_strict_flex_rejects_unavailable_kernel_without_dense_fallback(monkeypatch):
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    requests = []

    def unavailable(*, strict=False):
        requests.append(strict)

    monkeypatch.setattr(dspark, "_flex_kernel", unavailable)
    model = _tiny_model(require_compiled_flex=True)
    with pytest.raises(RuntimeError, match="requires compiled flex_attention"):
        dspark.require_compiled_flex_attention()
    with pytest.raises(RuntimeError, match="requires compiled flex_attention"):
        model(**_batch())
    assert requests == [True, True]
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    with pytest.raises(RuntimeError, match="TORCH_COMPILE_DISABLE=1"):
        dspark.require_compiled_flex_attention()
    assert requests == [True, True]


def test_strict_flex_resolves_the_inductor_fullgraph_path(
    monkeypatch, fresh_flex_kernel
):
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    invocations = []

    def compile_wrapper(fn, **kwargs):
        invocations.append((fn, kwargs))

        def fake_compiled(q, *args, **kwargs):
            # Confirm attention did route its Q through the compiled callable.
            invocations.append(q.shape)
            return torch.zeros_like(q[..., :8])

        return fake_compiled

    monkeypatch.setattr(torch, "compile", compile_wrapper)
    monkeypatch.setattr(dspark, "_flex_kernel", fresh_flex_kernel)
    model = _tiny_model(block_causal=True, require_compiled_flex=True, num_layers=1)
    result = model(**_batch(batch_size=1))
    assert torch.isfinite(result["total_loss"])
    assert invocations == [
        (flex.flex_attention, {"backend": "inductor", "fullgraph": True}),
        (1, 4, 4 * BLOCK, 16),
    ]
