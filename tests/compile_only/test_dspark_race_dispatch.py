# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DSpark draft head's race dispatch (`DSparkMarkovHead.sample_block`):
which op a sampled block takes, on CPU tensors with the ops replaced. The
test needs aiter, though no GPU: the top-n op it replaces
(`dspark_markov_sample`) and the TP group it patches (`aiter.dist.parallel_state`)
import it, so the test is in the compile-only suite."""

import inspect
import types

import torch

import atom.model_ops.spec_sampling.draft.dspark_markov_sample as dspark_markov_sample_mod
from atom.model_ops.spec_sampling.draft.markov_sample_launch import MarkovWork
from atom.models.deepseek_v4_dspark import DSparkMarkovHead


def test_a_sampled_block_races_only_up_to_the_races_rows(monkeypatch):
    """With the race armed (`DraftSampling.race`), `sample_block` hands a
    block of up to ``race.race_rows`` rows to `race_sample_block` (the shard's
    start and the TP group with it) and none to the top-n op; a larger block
    takes the top-n op. The host stages race rows by the same bound
    (`DraftQStaging.stage`), so nothing on the device marks the rows."""
    from aiter.dist import parallel_state

    import atom.model_ops.spec_sampling.draft.race_sample as race_mod
    from atom.models.dspark_draft import VocabShard

    max_bs, steps, vocab_size, world = 4, 2, 12, 3
    head = DSparkMarkovHead(vocab_size=vocab_size, rank=2)
    per_req = torch.zeros(max_bs)
    race = types.SimpleNamespace(race_rows=2)
    sampling = types.SimpleNamespace(
        q_store=(None, None, None),
        q_row_base=torch.arange(max_bs, dtype=torch.int32) * steps,
        temperatures=per_req,
        top_k=per_req,
        top_p=per_req,
        seed=None,
        position_stride=max_bs * vocab_size,
        work=(None,) * len(MarkovWork._fields),
        race=race,
    )
    shard = VocabShard(vocab_size // world, 1, world)
    group = object()
    raced, top_n = [], []

    def race_sample_block(*args):
        # (base, anchors, w1, w2, out, store, q_row_base, temps, seed,
        #  position stride, race work, vocab start, TP group)
        raced.append((args[0].shape[0], args[9], args[10], args[11], args[12]))
        args[4].copy_(args[1][:, None] + torch.arange(1, steps + 1))

    signature = inspect.signature(dspark_markov_sample_mod.dspark_markov_sample_tp)

    def sample_tp(*args):
        a = signature.bind(*args).arguments
        top_n.append(a["base_logits"].shape[0])
        a["out"].copy_(a["prev_ids"] + 1)

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    monkeypatch.setattr(race_mod, "race_sample_block", race_sample_block)
    monkeypatch.setattr(dspark_markov_sample_mod, "dspark_markov_sample_tp", sample_tp)
    for bs in (2, 3):
        anchors = torch.arange(bs) * 4
        drafts = head.sample_block(
            torch.randn(bs, steps, vocab_size // world), anchors, sampling, shard
        )
        assert torch.equal(drafts, anchors[:, None] + torch.arange(1, steps + 1))
    assert raced == [(2, max_bs * vocab_size, race, shard.vocab_start_idx, group)]
    assert top_n == [3] * steps
