# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Sampling temperature reaches every Megatron log-prob path.

The ops take ``temperature=`` as a keyword (they upcast and divide one row chunk
at a time), so a call site that drops it silently scores at T=1. Each test sets
``old_log_probs`` (and the sampler head) to the exact values at T, so a path that
applies T reports ``ppo_kl`` ~0 and equal head masses, and one that drops it does
not.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine

V, K, T = 13, 3, 0.5


class _HostIds(torch.Tensor):
    """Token ids whose ``.to("cuda")`` stays on the host, so the per-row paths
    (which move each row's ids to the GPU) run in the CPU suite."""

    def to(self, *args, **kwargs):
        if args and args[0] == "cuda":
            return self
        return super().to(*args, **kwargs)


def _model(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.Parameter(torch.randn(V, V, generator=g) * 3)


def _batch(w, sc: bool, temperature=T):
    """Two left-padded rows, with old log-probs and head at ``temperature``."""
    g = torch.Generator().manual_seed(1)
    seqs = torch.randint(0, V, (2, 7), generator=g)
    am = torch.ones(2, 7, dtype=torch.long)
    am[0, :2] = 0
    old = torch.zeros(2, 6)
    head_ids = torch.zeros(2, 6, K, dtype=torch.long)
    head_lp = torch.full((2, 6, K), float("-inf"))
    resp = torch.zeros(2, 6)
    with torch.no_grad():
        for r, start in ((0, 2), (1, 0)):
            ids = seqs[r, start:]
            lp = torch.log_softmax(w[ids[:-1]] / temperature, -1)
            n = ids.numel() - 1
            old[r, start : start + n] = lp.gather(-1, ids[1:, None])[:, 0]
            top = lp.topk(K, -1)
            head_ids[r, start : start + n] = top.indices
            head_lp[r, start : start + n] = top.values
            resp[r, start + 1 : start + n] = 1
    tensors = {
        "input_ids": seqs.as_subclass(_HostIds),
        "attention_mask": am,
        "old_log_probs": old,
        "rollout_log_probs": old.clone(),
        "response_mask": resp,
        "advantages": torch.tensor([1.0, -1.0]),
    }
    algo = {"dapo": {"clip_ratio_low": 0.2, "clip_ratio_high": 0.28}}
    if sc:
        tensors["rollout_topk_ids"] = head_ids
        tensors["rollout_topk_logprobs"] = head_lp
        algo["score_centering"] = {"enabled": True, "top_k": K}
    meta = {"algorithm": "dapo", "temperature": T, "dp_size": 1, "algo_config": algo}
    return DataProto(tensors=tensors, meta=meta)


def _base_engine(w, dynamic: bool):
    e = object.__new__(MegatronBaseEngine)
    e.engine_config = {}
    e._vocab_size = V
    e._logprob_chunk_size = 2
    e._dynamic_batch = dynamic
    e._max_tokens_per_gpu = 64
    e.module = SimpleNamespace(
        train=lambda: None, eval=lambda: None, set_is_first_microbatch=lambda: None
    )
    e._ddp = SimpleNamespace(zero_grad_buffer=lambda: None)
    e.optimizer = SimpleNamespace(zero_grad=lambda: None)
    e._forward_logits = lambda ids, model=None, upcast=False: w[ids]

    def packed(ids_list, model=None, upcast=False):
        offsets = [0]
        for ids in ids_list:
            offsets.append(offsets[-1] + ids.numel())
        return w[torch.cat(list(ids_list))], offsets

    e._forward_logits_packed = packed
    e._optimizer_step = lambda: 0.0
    e._sched_step = lambda: 0.0
    e.get_data_parallel_size = lambda: 1
    return e


def _assert_scored_at_t(metrics, sc: bool) -> None:
    assert metrics["ppo_kl_tok"] > 0
    assert abs(metrics["ppo_kl_sum"]) < 1e-4
    if sc:
        # Head log-probs at T: the trainer's head holds the sampler's mass.
        assert metrics["sc/train_head_mass_sum"] == pytest.approx(
            metrics["sc/sampler_head_mass_sum"], rel=1e-5
        )


@pytest.mark.parametrize("sc", [False, True], ids=["plain", "score_centering"])
@pytest.mark.parametrize("dynamic", [False, True], ids=["per_row", "packed"])
def test_update_policy_scores_at_the_sampling_temperature(sc, dynamic) -> None:
    w = _model()
    metrics = _base_engine(w, dynamic).engine_update_policy(_batch(w, sc))
    _assert_scored_at_t(metrics, sc)


@pytest.mark.parametrize("dynamic", [False, True], ids=["per_row", "packed"])
def test_compute_log_probs_scores_at_the_sampling_temperature(dynamic) -> None:
    w = _model()
    batch = _batch(w, sc=False)
    out = _base_engine(w, dynamic).engine_compute_log_probs(batch)
    mask = batch.tensors["attention_mask"][:, 1:].bool()
    torch.testing.assert_close(
        out.tensors["log_probs"][:, :-1][mask], batch.tensors["old_log_probs"][mask]
    )


def _pp_engine(w, monkeypatch):
    """The native PP update with Megatron's schedule replaced by one in-process
    forward/backward per microbatch."""

    def get_forward_backward_func():
        def run(*, forward_step_func, data_iterator, num_microbatches, **_):
            out = []
            for _ in range(num_microbatches):
                output, loss_func = forward_step_func(data_iterator, None)
                loss, metrics = loss_func(output)
                loss.backward()
                out.append(metrics)
            return out

        return run

    megatron = ModuleType("megatron")
    core = ModuleType("megatron.core")
    pipeline = ModuleType("megatron.core.pipeline_parallel")
    pipeline.get_forward_backward_func = get_forward_backward_func
    core.pipeline_parallel = pipeline
    core.parallel_state = ModuleType("megatron.core.parallel_state")
    megatron.core = core
    for name, mod in (
        ("megatron", megatron),
        ("megatron.core", core),
        ("megatron.core.pipeline_parallel", pipeline),
        ("megatron.core.parallel_state", core.parallel_state),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    e = object.__new__(MegatronNativeEngine)
    e.engine_config = {}
    e._vocab_size = V
    e._logprob_chunk_size = 2
    e._cp, e._ep, e._is_moe, e._is_last_stage = 1, 1, False, True
    e._r3_enabled = False
    e.module = SimpleNamespace(train=lambda: None, set_is_first_microbatch=lambda: None)
    e._ddp = SimpleNamespace(zero_grad_buffer=lambda: None)
    e.optimizer = SimpleNamespace(
        zero_grad=lambda: None, step=lambda: (True, torch.tensor(0.0), None)
    )
    e._pp_setup_config = lambda: None
    e._sched_step = lambda: 0.0
    e.get_data_parallel_size = lambda: 1
    e._collect_rows = lambda seqs, am: [
        (r, *MegatronBaseEngine._real_block(am[r])) for r in range(seqs.shape[0])
    ]
    e._build_microbatches = lambda seqs, rows: [
        {"rows": rows, "ids_list": [seqs[r, s : s + n] for r, s, n in rows]}
    ]
    e._pad_mbs_for_ep = lambda mbs: mbs

    def forward(model, mb):
        layouts, off = [], 0
        for ids in mb["ids_list"]:
            n = ids.numel()
            layouts.append({"length": n, "local_start": off, "local_end": off + n})
            off += n
        return w[torch.cat(mb["ids_list"])], layouts

    e._pp_forward_model = forward
    return e


@pytest.mark.parametrize("sc", [False, True], ids=["plain", "score_centering"])
def test_pp_update_policy_scores_at_the_sampling_temperature(sc, monkeypatch) -> None:
    w = _model()
    metrics = _pp_engine(w, monkeypatch)._pp_update_policy(_batch(w, sc))
    _assert_scored_at_t(metrics, sc)


@pytest.mark.parametrize("batch_tokens", [False, True], ids=["row", "batch"])
def test_pp_update_policy_reports_the_dense_loss(batch_tokens, monkeypatch) -> None:
    # Pipeline-forward, PP/CP > 1 and MoE native runs report as the dense loop:
    # the sum of rows normalized by the batch's tokens, else their mean.
    w = _model()

    def batch():
        b = _batch(w, sc=False)
        b.tensors["advantages"] = torch.tensor([1.0, 0.5])
        if batch_tokens:
            b.meta["batch_num_tokens"] = int(b.tensors["response_mask"].sum())
        return b

    pp = _pp_engine(w, monkeypatch)._pp_update_policy(batch())["loss"]
    dense = _base_engine(w, dynamic=False).engine_update_policy(batch())["loss"]
    assert dense < 0
    assert pp == pytest.approx(dense, rel=1e-5)


def test_pp_update_policy_takes_the_logits_of_an_output_head(monkeypatch) -> None:
    """A family whose last stage returns its final hidden states (DeepSeek-V4.1) hands the
    update ``HeadLogits`` in place of the logits, through every line of its loss."""
    g = torch.Generator().manual_seed(2)
    d = 5
    embed = torch.nn.Parameter(torch.randn(V, d, generator=g))
    head = torch.nn.Parameter(torch.randn(V, d, generator=g))
    e = _pp_engine(None, monkeypatch)
    e._spec = SimpleNamespace(
        caps=None, sequence_alignment=None, output_head=lambda engine: head
    )
    e.engine_config = {}

    def forward(model, mb):
        layouts, off = [], 0
        for ids in mb["ids_list"]:
            n = ids.numel()
            layouts.append({"length": n, "local_start": off, "local_end": off + n})
            off += n
        return embed[torch.cat(mb["ids_list"])], layouts

    e._pp_forward_model = forward
    with torch.no_grad():
        logits = embed @ head.t()

    _assert_scored_at_t(e._pp_update_policy(_batch(logits, sc=False)), sc=False)
    assert embed.grad is not None and head.grad is not None
