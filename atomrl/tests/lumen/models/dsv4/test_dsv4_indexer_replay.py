# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Training-side indexer replay in the real ``DeepSeekV4Attention`` (CPU).

The indexer's top-k is replaced by one that prefers a different compressed row at every
call, standing for near-ties that resolve differently between two forwards of the same
sample; the rows the attention attends to are read off the sparse attention kernel.
"""

from __future__ import annotations

import itertools
import sys

import pytest

torch = pytest.importorskip("torch")

from .dsv4_attention_cpu import BSZ, HIDDEN, SEQ, TOPK, attention_config


@pytest.fixture
def replay(dsv4):
    state = dsv4.attention.IndexerReplay
    state.clear_records()
    state.clear_recompute()
    yield state
    state.clear_records()
    state.clear_recompute()


@pytest.fixture
def attended(dsv4, monkeypatch):
    """The rows each attention forward attended to, in call order."""
    rows = []
    kernel = dsv4.attention._sparse_attn_fn

    def recording(q, kv, attn_sink, topk_idxs, *args, **kwargs):
        rows.append(topk_idxs.clone())
        return kernel(q, kv, attn_sink, topk_idxs, *args, **kwargs)

    monkeypatch.setattr(dsv4.attention, "_sparse_attn_fn", recording)
    return rows


def _attention(dsv4, pg_collection, monkeypatch, *, on=True, mode="sparse", coeff=0.0):
    """An attention whose indexer selects differently at every call, and the forwards
    of the indexer so far."""
    torch.manual_seed(0)
    config = attention_config(mode, coeff)
    config.dsv4_indexer_replay = on
    attn = dsv4.attention.DeepSeekV4Attention(
        config, layer_number=1, pg_collection=pg_collection
    )
    with torch.no_grad():
        attn.attn_sink.normal_()
        for name, param in attn.named_parameters():
            if name.endswith("ape"):
                param.normal_(std=0.1)

    calls = itertools.count()

    def drifting_topk(logits, topk):
        favored = torch.zeros_like(logits)
        favored[..., next(calls) % logits.shape[-1]] = 1e4
        score, indices = torch.topk(logits + favored, topk, dim=-1)
        return indices.to(torch.int32).masked_fill(score == -torch.inf, -1)

    indexer_module = sys.modules[type(attn.indexer).__module__]
    monkeypatch.setattr(
        indexer_module, "get_dsa_topk_fn", lambda backend: drifting_topk
    )
    indexer_runs = []
    attn.indexer.register_forward_hook(lambda *args: indexer_runs.append(1))
    return attn, indexer_runs


def _input(seed=0, seq=SEQ):
    torch.manual_seed(100 + seed)
    return torch.randn(seq, BSZ, HIDDEN, dtype=torch.bfloat16)


def _first_run(attn, x):
    """The run Megatron's checkpoint makes in the forward: a training layer, no grad."""
    attn.train()
    with torch.no_grad():
        return attn(x)[0]


def _recompute(attn, x):
    attn.train()
    out, _ = attn(x.clone().requires_grad_())
    out.float().sum().backward()
    return out.detach()


# ------------------------------------------------------------ recomputation


@pytest.mark.parametrize("on", [True, False], ids=["replay", "off"])
def test_recompute_takes_the_rows_of_the_first_run(
    dsv4, pg_collection, monkeypatch, replay, attended, on
):
    attn, indexer_runs = _attention(dsv4, pg_collection, monkeypatch, on=on)
    x = _input()
    first = _first_run(attn, x)
    recomputed = _recompute(attn, x)

    assert torch.equal(attended[0], attended[1]) == on
    if on:
        assert torch.equal(first, recomputed)
    # Nothing uses the scores of a recomputation without the KL: the indexer is skipped.
    assert len(indexer_runs) == (1 if on else 2)
    replay.check_recomputed()


def test_megatron_checkpoint_recomputes_with_the_rows_of_its_forward(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    from megatron.core.tensor_parallel import random

    # The checkpoint saves and restores the CUDA generator too; there is none on CPU.
    monkeypatch.setattr(random, "_get_cuda_rng_state", lambda **kwargs: None)
    monkeypatch.setattr(random, "_set_cuda_rng_state", lambda *args, **kwargs: None)
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    attn.train()
    x = _input().requires_grad_()

    out = random.checkpoint(lambda hidden: attn(hidden)[0], False, x)
    out.float().sum().backward()

    assert len(attended) == 2
    assert torch.equal(attended[0], attended[1])
    assert x.grad is not None
    replay.check_recomputed()


def test_micro_batches_recompute_in_forward_order(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    """A pipeline stage runs several micro batches before the first backward."""
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    x0, x1 = _input(0), _input(1)
    _first_run(attn, x0)
    _first_run(attn, x1)
    _recompute(attn, x0)
    _recompute(attn, x1)

    assert not torch.equal(attended[0], attended[1])
    assert torch.equal(attended[2], attended[0])
    assert torch.equal(attended[3], attended[1])
    replay.check_recomputed()


def test_recompute_with_the_kl_scores_but_takes_the_rows_of_the_first_run(
    dsv4, pg_collection, monkeypatch, replay, attended, logger
):
    attn, indexer_runs = _attention(dsv4, pg_collection, monkeypatch, coeff=0.01)
    x = _input()
    _first_run(attn, x)
    _recompute(attn, x)

    assert torch.equal(attended[0], attended[1])
    assert len(indexer_runs) == 2
    assert logger.values[0, 1] == 1 and logger.values[0, 0] > 0
    indexer_grads = [
        param.grad
        for name, param in attn.named_parameters()
        if name.startswith("indexer.") and param.grad is not None
    ]
    assert indexer_grads and all(bool(g.abs().sum() > 0) for g in indexer_grads)


def test_check_recomputed_reports_a_run_left_without_its_recomputation(
    dsv4, pg_collection, monkeypatch, replay
):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    _first_run(attn, _input())
    with pytest.raises(RuntimeError, match="left without their recomputation"):
        replay.check_recomputed()
    replay.clear_recompute()
    replay.check_recomputed()


# ------------------------------------------------------------ old log-probs -> update


def _old_log_probs(attn, replay, x, sample=b"sample"):
    attn.eval()
    with torch.no_grad(), replay.sequence(sample, record=True):
        return attn(x)[0]


def test_update_takes_the_rows_of_the_old_log_prob_forward(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    attn, indexer_runs = _attention(dsv4, pg_collection, monkeypatch)
    x = _input()
    old = _old_log_probs(attn, replay, x)
    with replay.sequence(b"sample", record=False):
        first = _first_run(attn, x)
    recomputed = _recompute(attn, x)

    assert torch.equal(attended[0], attended[1])
    assert torch.equal(attended[0], attended[2])
    assert torch.equal(old, first) and torch.equal(old, recomputed)
    assert len(indexer_runs) == 1
    replay.check_recomputed()


def test_update_without_recompute_takes_the_rows_of_the_old_log_prob_forward(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    x = _input()
    _old_log_probs(attn, replay, x)
    attn.train()
    with replay.sequence(b"sample", record=False):
        attn(x.clone().requires_grad_())

    assert torch.equal(attended[0], attended[1])
    replay.check_recomputed()


def test_update_of_a_sample_without_an_old_log_prob_forward_fails(
    dsv4, pg_collection, monkeypatch, replay
):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    x = _input()
    _old_log_probs(attn, replay, x)
    with (
        pytest.raises(RuntimeError, match="no rows of the old log-prob forward"),
        replay.sequence(b"another sample", record=False),
    ):
        _first_run(attn, x)


def test_a_new_old_log_prob_pass_drops_the_rows_of_the_last(
    dsv4, pg_collection, monkeypatch, replay
):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    x = _input()
    _old_log_probs(attn, replay, x)
    replay.clear_records()
    with (
        pytest.raises(RuntimeError, match="no rows of the old log-prob forward"),
        replay.sequence(b"sample", record=False),
    ):
        _first_run(attn, x)


def test_a_sample_seen_twice_in_a_pass_keeps_its_first_rows(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    attn, indexer_runs = _attention(dsv4, pg_collection, monkeypatch)
    x = _input()
    _old_log_probs(attn, replay, x)
    _old_log_probs(attn, replay, x)

    assert torch.equal(attended[0], attended[1])
    assert len(indexer_runs) == 1


def test_rows_of_a_forward_of_another_length_fail(
    dsv4, pg_collection, monkeypatch, replay
):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    _old_log_probs(attn, replay, _input())
    with (
        pytest.raises(RuntimeError, match="kept rows of a"),
        replay.sequence(b"sample", record=False),
    ):
        _first_run(attn, _input(seq=SEQ - 4))


def test_a_samples_forward_cannot_open_inside_another(replay):
    with (
        replay.sequence(b"sample", record=True),
        pytest.raises(RuntimeError, match="already open"),
        replay.sequence(b"another sample", record=True),
    ):
        pass
    with replay.sequence(b"another sample", record=True):
        pass


# ------------------------------------------------------------ the rollout's rows


def _rollout_rows(seed=0):
    """Rows another engine selected for the sample: for each token, among the
    compressed rows it sees."""
    generator = torch.Generator().manual_seed(seed)
    rows = torch.full((BSZ, SEQ, TOPK), -1, dtype=torch.int32)
    for b, t in itertools.product(range(BSZ), range(SEQ)):
        picked = torch.randperm((t + 1) // 4, generator=generator)[:TOPK]
        rows[b, t, : len(picked)] = picked.int()
    return rows


def test_forwards_take_the_rows_handed_in_with_the_sample(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    attn, indexer_runs = _attention(dsv4, pg_collection, monkeypatch)
    x, rows = _input(), _rollout_rows()
    attn.eval()
    with torch.no_grad(), replay.sequence(b"sample", record=False, rows={0: rows}):
        old = attn(x)[0]
    with replay.sequence(b"sample", record=False, rows={0: rows}):
        first = _first_run(attn, x)
    recomputed = _recompute(attn, x)

    # The compressed rows follow the SEQ tokens in what the kernel attends to.
    expected = torch.where(rows < 0, -1, rows + SEQ)
    assert len(attended) == 3
    for run in attended:
        assert torch.equal(run[..., -TOPK:], expected)
    assert torch.equal(old, first) and torch.equal(old, recomputed)
    assert indexer_runs == []
    assert replay._records == {}
    replay.check_recomputed()


def test_rows_handed_in_come_before_the_rows_kept_for_the_sample(
    dsv4, pg_collection, monkeypatch, replay, attended
):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch)
    x, rows = _input(), _rollout_rows()
    _old_log_probs(attn, replay, x)
    with replay.sequence(b"sample", record=False, rows={0: rows}):
        _first_run(attn, x)

    assert not torch.equal(attended[0], attended[1])
    assert torch.equal(attended[1][..., -TOPK:], torch.where(rows < 0, -1, rows + SEQ))


# ------------------------------------------------------------ where it does not apply


def test_dense_attention_has_no_rows_to_replay(
    dsv4, pg_collection, monkeypatch, replay
):
    attn, indexer_runs = _attention(dsv4, pg_collection, monkeypatch, mode="dense")
    x = _input()
    _old_log_probs(attn, replay, x)
    with replay.sequence(b"another sample", record=False):
        _first_run(attn, x)
    _recompute(attn, x)

    assert indexer_runs == []
    replay.check_recomputed()


def test_off_never_reads_or_keeps_rows(dsv4, pg_collection, monkeypatch, replay):
    attn, _ = _attention(dsv4, pg_collection, monkeypatch, on=False)
    x = _input()
    with replay.sequence(b"sample", record=False):
        _first_run(attn, x)
    replay.check_recomputed()
