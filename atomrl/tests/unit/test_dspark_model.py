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
