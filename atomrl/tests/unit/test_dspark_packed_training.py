# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import math
import threading

import pytest
import torch
from atomrl.trainer.callbacks import Callback, CheckpointCallback
from atomrl.trainer.spec_distill_trainer import _DisaggRowFetcher

from tests.unit.dspark_streaming_harness import Harness, default_conversations

PACKED = (
    "algorithm.spec_distill.anchor_allocation=packed",
    "algorithm.spec_distill.loss_denominator=count",
    "algorithm.spec_distill.ce_label=teacher_argmax",
    "algorithm.spec_distill.loss_chunk_anchors=2",
    "algorithm.spec_distill.pack_step_limit=1",
    "algorithm.draft.block_causal=true",
    "num_training_steps=1",
)


@pytest.mark.parametrize("prefetch", ["0", "1"])
def test_packed_run_uses_disjoint_held_out_rows_and_fixed_eval(
    tmp_path, monkeypatch, prefetch
):
    monkeypatch.setenv("ATOMRL_DISAGG_PREFETCH", prefetch)
    harness = Harness(tmp_path, monkeypatch, default_conversations(7))
    trainer = harness.ready_trainer(
        *PACKED,
        "algorithm.spec_distill.pack_length=1024",
        "eval.enabled=true",
        "eval.num_samples=2",
        "eval.micro_batch_size=3",
    )
    before = torch.random.get_rng_state()
    first = trainer.run_validation()
    assert torch.equal(before, torch.random.get_rng_state())
    torch.manual_seed(302)
    assert trainer.run_validation() == first
    assert math.isfinite(first["eval/loss"])
    assert "eval/eal" in first

    p = next(trainer._draft_model.parameters())
    weight = p.detach().clone()
    checked = []

    class CheckGradientLifetime(Callback):
        def on_step_end(self, trainer, step, metrics):
            assert all(p.grad is None for p in trainer._draft_model.parameters())
            assert all(p.grad is None for p in trainer._optimizer.fp32_params)
            checked.append(step)

    trainer.callbacks.insert(0, CheckGradientLifetime())
    trainer.train()
    assert checked == [0]
    assert not torch.equal(weight, p)
    assert math.isfinite(trainer.last_metrics["loss"])
    assert "eal" in trainer.last_metrics
    eval_rows, train_rows = {}, {}
    for _, step, ids, mask, _ in harness.cluster.submitted:
        rows = [tuple(row[valid.bool()].tolist()) for row, valid in zip(ids, mask)]
        (eval_rows if step < 0 else train_rows).update(dict.fromkeys(rows))
    assert len(eval_rows) == 2 and len(train_rows) == 5
    assert not set(eval_rows).intersection(train_rows)
    assert not harness.cluster.published


def test_packed_eval_fills_each_teacher_once_and_consumes_in_order(
    tmp_path, monkeypatch
):
    harness = Harness(tmp_path, monkeypatch)
    trainer = harness.ready_trainer(*PACKED, "algorithm.spec_distill.pack_length=160")
    attn = torch.ones((1, 160), dtype=torch.long)
    eval_rows = [(i * attn, attn, attn) for i in range(1, 6)]
    load = trainer._load_disagg_rows
    in_flight = []

    def record(manifest, rows):
        in_flight.append(
            (
                manifest["batch_id"],
                len(harness.cluster.submitted),
                len(harness.cluster.published),
            )
        )
        return load(manifest, rows)

    monkeypatch.setattr(trainer, "_load_disagg_rows", record)
    assert len(trainer._build_packed_eval_cache(eval_rows)) == 5
    assert in_flight == [(-1, 2, 2), (-2, 3, 2), (-3, 4, 2), (-4, 5, 2), (-5, 5, 1)]
    assert [(replica, step) for replica, step, *_ in harness.cluster.submitted] == [
        (0, -1),
        (1, -2),
        (0, -3),
        (1, -4),
        (0, -5),
    ]
    assert not harness.cluster.published


def test_packed_row_with_supervision_truncated_away_is_retained(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch)
    trainer = harness.ready_trainer(*PACKED, "algorithm.spec_distill.pack_length=160")
    trainer.config.policy.max_total_sequence_length = 48
    trainer._preprocessed = [
        {"input_ids": [42] * 48, "loss_mask": [0] * 47 + [1]},
    ]
    trainer._prepare_training_packs()
    trainer.train()
    assert len(harness.cluster.submitted) == 1
    _, _, ids, attention, loss = harness.cluster.submitted[0]
    assert ids.shape == (1, 47) and attention.all() and not loss.any()
    assert trainer.last_metrics["loss"] == 0


@pytest.mark.parametrize("background", [False, True])
def test_odd_manifest_is_fetched_once_with_explicit_rank_bounds(
    tmp_path, monkeypatch, background
):
    harness = Harness(tmp_path, monkeypatch, default_conversations(3))
    trainer = harness.ready_trainer(*PACKED, "algorithm.spec_distill.pack_length=256")
    trainer._world_size = 2
    trainer._prepare_training_packs()
    manifest = trainer._receive_disaggregated_manifest(
        trainer._submit_disaggregated_teacher_batch(0)
    )
    plan, step = trainer._pack_at(0)
    sizes = []
    fetcher = _DisaggRowFetcher(trainer) if background else None
    try:
        for rank in range(2):
            rows = list(range(*plan.rank_bounds(step, rank)))
            if fetcher is not None:
                fetcher.submit(manifest, rows)
                fetched, _, _ = fetcher.get()
            else:
                fetched, _, _ = trainer._load_disagg_rows(manifest, rows)
            sizes.append(len(fetched))
    finally:
        if fetcher is not None:
            fetcher.stop()
    assert sorted(sizes) == [1, 2]
    assert harness.cluster.fetched == manifest["mooncake_keys"]
    assert not harness.cluster.published


def test_unequal_packs_take_one_backward_and_use_the_same_collectives(
    tmp_path, monkeypatch
):
    harness = Harness(tmp_path, monkeypatch, default_conversations(3))
    trainers = [
        harness.ready_trainer(*PACKED, "algorithm.spec_distill.pack_length=256")
        for _ in range(2)
    ]
    events = [[], []]
    sizes = [None, None]
    manifest = {}
    rank = 0
    thread = threading.get_ident()

    def broadcast(shared, src):
        assert threading.get_ident() == thread and src == 0
        events[rank].append("manifest")
        if rank == 0:
            manifest.update(shared[0])
        else:
            shared[0] = manifest

    def all_reduce(values, op):
        assert threading.get_ident() == thread
        events[rank].append(op)
        if op == torch.distributed.ReduceOp.MAX:
            assert values.ndim == 0 and values.item() == 0

    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    for rank, trainer in enumerate(trainers):
        trainer._rank = rank
        trainer._world_size = 2
        trainer._is_distributed = True
        trainer._prepare_training_packs()
        original = trainer._forward_pack

        def track(rows, loss, run=original, i=rank):
            sizes[i] = len(rows)
            result = run(rows, loss)
            result["total_loss"].register_hook(lambda _: events[i].append("backward"))
            return result

        trainer._forward_pack = track
        trainer.train()
    assert sorted(sizes) == [1, 2]
    assert (
        events[0]
        == events[1]
        == [
            "manifest",
            torch.distributed.ReduceOp.MAX,
            "backward",
            torch.distributed.ReduceOp.SUM,
        ]
    )


def test_packed_fetch_agrees_on_failure_on_training_thread(tmp_path, monkeypatch):
    trainer = Harness(tmp_path, monkeypatch).trainer(*PACKED)
    trainer._is_distributed = True
    trainer._device = torch.device("cpu")
    thread = threading.get_ident()

    def all_reduce(status, op):
        assert threading.get_ident() == thread
        assert op == torch.distributed.ReduceOp.MAX
        assert status.item() == 0
        status.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    with pytest.raises(RuntimeError, match="another rank"):
        trainer._fetch_packed_rows(lambda: object())


@pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason="requires torch.optim.Muon"
)
def test_packed_muon_resume_replays_the_same_second_step(tmp_path, monkeypatch):
    class Interrupted(Exception):
        pass

    class StopAfterSave(Callback):
        def on_step_end(self, trainer, step, metrics):
            raise Interrupted

    def prepare(name, *overrides):
        directory = tmp_path / name
        directory.mkdir()
        harness = Harness(directory, monkeypatch)
        opts = (
            *PACKED,
            "algorithm.spec_distill.pack_length=160",
            "algorithm.spec_distill.pack_step_limit=2",
            "num_training_steps=2",
            "policy.optimizer=muon",
            "policy.muon_lr=0.005",
            "policy.min_lr=0",
            *overrides,
        )
        return harness, opts, harness.ready_trainer(*opts)

    _, _, continuous = prepare("continuous")
    continuous.train()
    harness, opts, interrupted = prepare("interrupted")
    interrupted.callbacks = [
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=1),
        StopAfterSave(),
    ]
    with pytest.raises(Interrupted):
        interrupted.train()

    torch.manual_seed(867)
    resumed = harness.ready_trainer(*opts, "checkpointing.resume=true")
    assert resumed.global_step == 1
    adamw_lr, muon_lr = resumed._scheduler.get_last_lr()
    assert adamw_lr > 0 and muon_lr == pytest.approx(adamw_lr / 2)
    resumed.train()
    for lhs, rhs in zip(
        continuous._optimizer.fp32_params, resumed._optimizer.fp32_params, strict=True
    ):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    assert (
        continuous._scheduler.get_last_lr()
        == resumed._scheduler.get_last_lr()
        == [0, 0]
    )
