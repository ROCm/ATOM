# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DDP's overlapped gradient reduce-scatter in the base loop and native schedule."""

from __future__ import annotations

import json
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
    from atomrl.engine.training import megatron_base_engine as base

    monkeypatch.setattr(
        base, "nullcontext", lambda: pytest.fail("unneeded backward context")
    )
    eng = _engine(
        monkeypatch, overlap=False, bins=[[0], [1], [2, 3]], lossless_rows={2, 3}
    )
    eng.engine_update_policy(_batch())
    assert eng.backwards == [False, False]


def test_sft_update_reports_a_skipped_update(monkeypatch):
    real = torch.tensor
    # The global token count is a device tensor; these fakes need none.
    monkeypatch.setattr(
        torch, "tensor", lambda data, *a, device=None, **k: real(data, *a, **k)
    )
    eng = _engine(monkeypatch, overlap=False, bins=[])
    eng.engine_config = {"skip_nonfinite_grad": True}
    eng._update_skipped = True
    eng.get_data_parallel_group = lambda: None
    batch = SimpleNamespace(
        meta={"dp_size": 1},
        tensors={
            "input_ids": torch.ones(1, 1, dtype=torch.long),
            "loss_mask": torch.ones(1, 1),
        },
    )
    assert eng._engine_update_sft(batch)["nonfinite_update_skipped"] == 1.0


def test_dense_update_reports_a_skipped_update(monkeypatch):
    eng = _engine(monkeypatch, overlap=False, bins=[[0, 1], [2, 3]])
    eng.engine_config = {"skip_nonfinite_grad": True}

    def skipped_step():
        eng._update_skipped = True
        return 0.0

    eng._optimizer_step = skipped_step
    assert eng.engine_update_policy(_batch())["nonfinite_update_skipped"] == 1.0


def test_sft_refuses_overlap(monkeypatch):
    eng = _engine(monkeypatch, overlap=True, bins=[])
    with pytest.raises(NotImplementedError, match="overlap_grad_reduce"):
        eng._engine_update_sft(_batch())


def native_engine(monkeypatch, tmp_path, options, ddp):
    """A `MegatronNativeEngine` whose `initialize()` runs without a device or a process group, on a
    linear layer in place of the GPT model and `ddp` in place of Megatron's DDP."""
    pytest.importorskip("megatron.core", exc_type=ImportError)
    from atomrl.engine.training import megatron_native_engine as native
    from megatron.core import (
        distributed,
        optimizer,
        optimizer_param_scheduler,
        parallel_state,
    )
    from megatron.core.models.gpt import gpt_layer_specs, gpt_model
    from megatron.core.tensor_parallel import random

    config = {
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "hidden_size": 4,
        "intermediate_size": 8,
        "vocab_size": 8,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    eng = MegatronNativeEngine({}, options, {}, str(tmp_path))
    model = torch.nn.Linear(4, 4)
    monkeypatch.setattr(model, "cuda", lambda: model)
    for name in ("is_initialized", "is_pipeline_first_stage", "is_pipeline_last_stage"):
        monkeypatch.setattr(parallel_state, name, lambda: True)
    monkeypatch.setattr(random, "model_parallel_cuda_manual_seed", lambda seed: None)
    monkeypatch.setattr(gpt_model, "GPTModel", lambda **kw: model)
    monkeypatch.setattr(
        gpt_layer_specs, "get_gpt_layer_with_transformer_engine_spec", lambda **kw: None
    )
    monkeypatch.setattr(native, "load_hf_safetensors", lambda path: {})
    monkeypatch.setattr(native, "hf_to_megatron", lambda *a, **kw: model.state_dict())
    monkeypatch.setattr(eng, "_rank", lambda: 0)
    monkeypatch.setattr(eng, "get_data_parallel_size", lambda: 1)
    monkeypatch.setattr(distributed, "DistributedDataParallel", ddp)
    monkeypatch.setattr(optimizer, "OptimizerConfig", SimpleNamespace)
    monkeypatch.setattr(
        optimizer,
        "get_megatron_optimizer",
        lambda *a, **kw: SimpleNamespace(scale_loss=lambda loss: loss),
    )
    monkeypatch.setattr(
        optimizer_param_scheduler, "OptimizerParamScheduler", lambda *a, **kw: object()
    )
    return eng


@pytest.mark.parametrize("overlap", [True, False])
def test_native_schedule_uses_ddp_no_sync_only_with_overlap(
    monkeypatch, tmp_path, overlap
):
    def ddp(*, ddp_config, **kwargs):
        assert ddp_config.overlap_grad_reduce is overlap
        return _DDP()

    options = {"overlap_grad_reduce": overlap}
    eng = native_engine(monkeypatch, tmp_path, options, ddp)
    eng.initialize()
    eng._pp_setup_config()

    if not overlap:
        assert getattr(eng._tfcfg, "no_sync_func", None) is None
        return
    assert eng._tfcfg.no_sync_func is not None
    with eng._tfcfg.no_sync_func():
        assert eng._ddp.in_no_sync
    assert not eng._ddp.in_no_sync
