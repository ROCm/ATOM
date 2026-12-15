# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DDP's overlapped gradient reduce-scatter in the base loop and native schedule."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from atomrl.engine.training.megatron_base_engine import (
    _ON_POLICY_STATS,
    MegatronBaseEngine,
)
from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine


class _DDP:
    def __init__(self):
        self.in_no_sync = False

    def zero_grad_buffer(self):
        pass

    @contextmanager
    def no_sync(self):
        self.in_no_sync = True
        try:
            yield
        finally:
            self.in_no_sync = False


def _engine(monkeypatch, overlap, bins, lossless_rows=()):
    # The loop moves token ids to the device; these fakes need none.
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
    eng = object.__new__(MegatronBaseEngine)
    eng.engine_config = {}
    eng.get_data_parallel_size = lambda: 1
    eng._overlap_grad_reduce = overlap
    eng._ddp = _DDP()
    eng.module = SimpleNamespace(
        train=lambda: None, set_is_first_microbatch=lambda: None
    )
    eng.optimizer = SimpleNamespace(zero_grad=lambda: None)
    eng._dynamic_batch = True
    eng._max_tokens_per_gpu = 64
    eng._build_bins = lambda lengths, budget: bins
    eng._optimizer_step = lambda: 0.0
    eng._sched_step = lambda: 0.0
    eng.backwards = []

    def forward(ids_list, model, upcast=True):
        logits = torch.ones(sum(len(i) for i in ids_list), 4, requires_grad=True)
        logits.register_hook(lambda g: eng.backwards.append(eng._ddp.in_no_sync) or g)
        offsets = [0]
        for i in ids_list:
            offsets.append(offsets[-1] + len(i))
        return logits, offsets

    eng._forward_logits_packed = forward
    eng._token_logprob_train = lambda seg, ids, **_k: (seg.sum(-1), None)

    def row_loss(t, r, start, token_lp, *a, **k):
        if r in lossless_rows:
            return None, None
        stats = {"loss": 0.0, "ppo_kl_sum": 0.0, "ppo_kl_tok": 0.0}
        stats.update(
            rc_kl_sum=0.0, rc_kl_tok=0.0, sc={}, **dict.fromkeys(_ON_POLICY_STATS, 0.0)
        )
        return token_lp.sum(), stats

    eng._row_policy_loss = row_loss
    return eng


def _batch(rows=4, length=6):
    ids = torch.arange(rows * length).view(rows, length)
    return SimpleNamespace(
        batch_size=rows,
        meta={"dp_size": 1, "algorithm": "grpo"},
        tensors={"input_ids": ids, "attention_mask": torch.ones_like(ids)},
    )


def test_every_backward_but_the_last_holds_the_reduce_scatter(monkeypatch):
    # Without no_sync, DDP's hooks would start a bucket's reduce-scatter after
    # the first micro batch, before the others had added their gradients.
    eng = _engine(monkeypatch, overlap=True, bins=[[0], [1, 2], [3]])
    eng.engine_update_policy(_batch())
    assert eng.backwards == [True, True, False]


def test_the_last_backward_runs_even_without_a_loss(monkeypatch):
    # It is the one that issues the reduce-scatter that finish_grad_sync waits on.
    eng = _engine(
        monkeypatch, overlap=True, bins=[[0, 1], [2, 3]], lossless_rows={2, 3}
    )
    eng.engine_update_policy(_batch())
    assert eng.backwards == [True, False]


@pytest.mark.parametrize("no_loss", [False, True])
def test_per_sequence_overlap_issues_only_last_reduction(monkeypatch, no_loss):
    from atomrl.workers.actor_worker import AtomActorWorker

    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": {"overlap_grad_reduce": True}}, {}
    )
    eng = _engine(
        monkeypatch,
        config["overlap_grad_reduce"],
        [],
        lossless_rows={2} if no_loss else (),
    )
    eng.engine_config = config
    eng._dynamic_batch = False
    eng._forward_logits = lambda ids, **kw: eng._forward_logits_packed([ids], **kw)[0]
    eng.engine_update_policy(_batch(rows=3))
    assert eng.backwards == [True, True, False]


def test_without_overlap_nothing_is_held(monkeypatch):
    eng = _engine(
        monkeypatch, overlap=False, bins=[[0], [1], [2, 3]], lossless_rows={2, 3}
    )
    eng.engine_update_policy(_batch())
    assert eng.backwards == [False, False]


def test_sft_refuses_overlap(monkeypatch):
    eng = _engine(monkeypatch, overlap=True, bins=[])
    with pytest.raises(NotImplementedError, match="overlap_grad_reduce"):
        eng._engine_update_sft(_batch())


@pytest.mark.parametrize("overlap", [True, False])
def test_native_schedule_uses_ddp_no_sync_only_with_overlap(monkeypatch, overlap):
    # MoE, PP and CP use Megatron's schedule instead of the base update loop.
    # Its no_sync_func brackets every backward except the last microbatch's.
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.distributed",
        SimpleNamespace(finalize_model_grads=lambda *_: None),
    )
    eng = object.__new__(MegatronNativeEngine)
    eng._ddp = _DDP()
    eng._overlap_grad_reduce = overlap
    eng._tfcfg = SimpleNamespace(no_sync_func=None)
    eng.optimizer = SimpleNamespace(scale_loss=lambda loss: loss)
    eng._pp_setup_config()

    if not overlap:
        assert eng._tfcfg.no_sync_func is None
        return
    assert eng._tfcfg.no_sync_func is not None
    with eng._tfcfg.no_sync_func():
        assert eng._ddp.in_no_sync
    assert not eng._ddp.in_no_sync
