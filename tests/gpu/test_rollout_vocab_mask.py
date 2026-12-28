# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""`Config.true_vocab_size`: the padding tail of a padded vocabulary.

Qwen3-8B carries 151936 embedding rows for 151665 real tokens. Those rows are
neither zero nor -inf on that checkpoint -- they are copies of an existing
embedding -- so the sampler reaches them and can return an id the tokenizer
cannot decode, while the trainer masks exactly those positions on its side.
"""

from dataclasses import fields

import pytest
import torch

from atom.config import Config
from atom.model_engine.model_runner import ModelRunner
from atom.rollout.model_runner_ext import RLHFModelRunner


def _config(**overrides):
    values = {"true_vocab_size": 0}
    values.update(overrides)
    return type("_Cfg", (), values)()


def _checked(true_vocab_size, vocab_size=151936):
    runner = object.__new__(RLHFModelRunner)
    runner._true_vocab_size = true_vocab_size
    runner._check_true_vocab_size(_config(hf_config=_config(vocab_size=vocab_size)))


# ── what the number is allowed to be ──────────────────────────────────────


def test_true_vocab_size_survives_the_engine_kwarg_filter():
    """`LLMEngine.__init__` keeps only kwargs naming a `Config` field.

    That filter is what lets a caller pass `true_vocab_size` to an ATOM build
    that does not know it. It also means a rename here turns the mask off in
    silence rather than raising, so pin the name.
    """
    engine_kwargs = {"true_vocab_size": 151665, "not_a_config_field": 1}
    config_fields = {f.name for f in fields(Config)}
    assert {k: v for k, v in engine_kwargs.items() if k in config_fields} == {
        "true_vocab_size": 151665
    }


def test_a_value_above_the_checkpoint_is_refused():
    """It counts real tokens, so it cannot exceed the rows there are.

    One vocabulary's count against another's checkpoint masks nothing, which
    is the exact failure this path exists to prevent -- so it raises instead.
    """
    with pytest.raises(ValueError, match="exceeds the checkpoint"):
        _checked(200000)


def test_a_negative_value_is_refused():
    """The other way a wrong number masks nothing instead of saying so."""
    with pytest.raises(ValueError, match="expected >= 0"):
        _checked(-1)


def test_a_value_inside_the_checkpoint_is_accepted():
    _checked(151665)


def test_the_default_masks_nothing_and_checks_nothing():
    """0 is every model whose embedding matrix matches its tokenizer."""
    _checked(0, vocab_size=0)


# ── what it does to the logits ────────────────────────────────────────────


def _postprocess(monkeypatch, true_vocab_size, logits):
    """The logits every sampling path takes (``compute_logits``), the model's
    being ``logits``."""
    monkeypatch.setattr(ModelRunner, "compute_logits", lambda self, hidden: logits)
    runner = object.__new__(RLHFModelRunner)
    runner._true_vocab_size = true_vocab_size
    return runner.compute_logits(None)


def test_a_masked_vocabulary_binds_no_verify_head(monkeypatch):
    """A verify head picks over the padded shards: no ids of it may stand in
    for the masked logits."""
    monkeypatch.setattr(
        ModelRunner,
        "_bind_verify_head",
        lambda self: setattr(self, "verify_head", "bound"),
    )
    for true_vocab_size, expected in ((151665, None), (0, "bound")):
        runner = object.__new__(RLHFModelRunner)
        runner._true_vocab_size = true_vocab_size
        runner._bind_verify_head()
        assert runner.verify_head == expected


def test_the_padding_tail_is_the_only_thing_masked(monkeypatch):
    logits = torch.arange(10, dtype=torch.float32).reshape(2, 1, 5)
    original = logits.clone()

    masked = _postprocess(monkeypatch, 3, logits)

    assert torch.equal(masked[..., :3], original[..., :3])
    assert torch.isneginf(masked[..., 3:]).all()


@pytest.mark.parametrize(
    "num_vocab_shards, vocab_shard_size, true_vocab_size",
    [
        (4, 5, 18),  # the tail inside the last shard
        (4, 5, 15),  # the tail exactly the last shard
        (4, 5, 12),  # the tail from inside the third shard over the last
        (8, 3, 22),  # V = 22 not a multiple of 8: one id of the last shard
        (8, 3, 1),  # every shard past the first id masked
    ],
)
def test_sharded_logits_mask_the_same_ids_as_contiguous_logits(
    monkeypatch, num_vocab_shards, vocab_shard_size, true_vocab_size
):
    """The DP head's all2all logits (`ParallelLMHead.forward`,
    ``num_vocab_shards`` vocab shards a token, each a strided view of the
    receive buffer) mask exactly the ids contiguous logits mask, from the
    true vocabulary's end on, whichever shard it lies in; the receive
    buffer's padded tokens are not touched."""
    num_tokens = 3
    recv = torch.randn(num_vocab_shards, num_tokens + 2, vocab_shard_size)
    padded = recv[:, num_tokens:].clone()
    sharded = recv[:, :num_tokens].permute(1, 0, 2)
    contiguous = sharded.reshape(num_tokens, -1).clone()

    masked = _postprocess(monkeypatch, true_vocab_size, sharded)
    contiguous[:, true_vocab_size:] = float("-inf")

    assert masked.data_ptr() == recv.data_ptr()  # masked in place, no copy
    assert torch.equal(masked.reshape(num_tokens, -1), contiguous)
    assert torch.equal(recv[:, num_tokens:], padded)


def test_greedy_would_have_sampled_a_padding_id(monkeypatch):
    """The counters cannot show this: it is about which id comes back."""
    logits = torch.tensor([[[1.0, 2.0, 9.0]]])
    assert int(logits.flatten(1).argmax(-1)) == 2  # a padding row, unmasked

    masked = _postprocess(monkeypatch, 2, logits.clone())

    assert int(masked.flatten(1).argmax(-1)) == 1


def test_zero_leaves_the_logits_untouched(monkeypatch):
    logits = torch.tensor([[[1.0, 2.0, 9.0]]])

    masked = _postprocess(monkeypatch, 0, logits.clone())

    assert torch.equal(masked, logits)


def test_a_vocabulary_that_is_not_padded_is_untouched(monkeypatch):
    """`true_vocab_size` the whole vocabulary: nothing to mask, and no slice
    that would silently drop the last real token."""
    logits = torch.tensor([[[1.0, 2.0, 9.0]]])

    masked = _postprocess(monkeypatch, 3, logits.clone())

    assert torch.equal(masked, logits)
