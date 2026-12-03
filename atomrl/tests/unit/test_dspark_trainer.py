# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SpecDistillTrainer's streaming disaggregated DSpark path, on one CPU.

See ``dspark_streaming_harness`` for what is real here and what is a stand-in.
"""

from __future__ import annotations

import math
import random
import threading

import numpy as np
import pytest
import torch
from atomrl.engine.inference.atom_teacher_ray import TEACHER_RAY_NAMESPACE
from atomrl.models import DSparkModel
from atomrl.quantization import mxfp4_training
from atomrl.trainer import spec_distill_trainer
from atomrl.trainer.callbacks import Callback, CheckpointCallback, EvalCallback
from atomrl.trainer.spec_distill_trainer import SpecDistillTrainer
from atomrl.transfer.mooncake_config import MooncakeConfig
from atomrl.utils.checkpoint import (
    CheckpointManager,
    capture_rng_state,
    restore_distributed_rng_state,
    restore_rng_state,
)

from tests.unit.dspark_streaming_harness import (
    AUX_LAYERS,
    HIDDEN,
    VOCAB,
    Harness,
    conversation,
)

STREAMING = "algorithm.spec_distill.sequential_mode"
EVAL_ON = ("eval.enabled=true", "eval.num_samples=4", "eval.micro_batch_size=2")


@pytest.fixture
def harness(tmp_path, monkeypatch):
    return Harness(tmp_path, monkeypatch)


class _Recorder(Callback):
    """Keeps each step's metrics and a copy of the draft's weights."""

    def __init__(self):
        self.steps: list[int] = []
        self.metrics: list[dict[str, float]] = []
        self.weights: list[list[torch.Tensor]] = []
        self.masters: list[list[torch.Tensor]] = []
        self.schedule_epochs: list[int] = []
        self.began = 0
        self.ended = 0

    def on_train_begin(self, trainer):
        self.began += 1

    def on_train_end(self, trainer):
        self.ended += 1

    def on_step_begin(self, trainer, step):
        # The draft samples its anchors from the global generator. Seeding per
        # step makes a step's result independent of how the run got there.
        torch.manual_seed(1000 + step)

    def on_step_end(self, trainer, step, metrics):
        self.steps.append(step)
        self.metrics.append(dict(metrics))
        self.weights.append(_weights(trainer))
        self.masters.append(_masters(trainer))
        self.schedule_epochs.append(trainer._scheduler.last_epoch)


class _StopAfter(Callback):
    class Stopped(Exception):
        pass

    def __init__(self, step: int):
        self._step = step

    def on_step_end(self, trainer, step, metrics):
        if step == self._step:
            raise self.Stopped


def _weights(trainer) -> list[torch.Tensor]:
    return [p.detach().clone() for p in trainer._draft_model.parameters()]


def _masters(trainer) -> list[torch.Tensor]:
    return [p.detach().clone() for p in trainer._optimizer.fp32_params]


def _moments(trainer) -> list[torch.Tensor]:
    return [
        trainer._optimizer.state[p]["exp_avg"].detach().clone()
        for p in trainer._optimizer.fp32_params
    ]


def _same(left: list[torch.Tensor], right: list[torch.Tensor]) -> bool:
    return len(left) == len(right) and all(
        torch.equal(a, b) for a, b in zip(left, right)
    )


def _row_lengths(trainer, indices) -> list[int]:
    return [len(trainer._preprocessed[i]["input_ids"]) for i in indices]


def _live_fetchers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "disagg-row-fetcher"]


# ---------------------------------------------------------------------------
# Which configurations are accepted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ((f"{STREAMING}=null",), "only supported together"),
        (("algorithm.spec_distill.draft_type=eagle3",), "only supported together"),
        (("algorithm.teacher.inference_backend=hf",), "inference_backend=atom"),
        (("algorithm.teacher.transport=mori",), "transport=mooncake"),
        (("mooncake.enable_gpu_direct=true",), "enable_gpu_direct=false"),
        (("mooncake.protocol=udp",), "protocol"),
        (("mooncake.master_server_address=''",), "master_server_address"),
        (("algorithm.spec_distill.teacher_replicas=0",), "teacher_replicas"),
        (("algorithm.draft.resume_from=/earlier_run",), "from_scratch=false"),
    ],
)
def test_setup_rejects_an_unsupported_combination(harness, overrides, message):
    trainer = harness.trainer(*overrides)

    with pytest.raises(ValueError, match=message):
        trainer.setup()

    # Refused before anything was connected or built.
    assert harness.cluster.ray_init is None
    assert harness.cluster.stores == []
    assert trainer._draft_model is None


def test_extra_eval_slices_are_refused_outside_streaming_mode(harness):
    trainer = harness.trainer(
        f"{STREAMING}=null",
        "algorithm.spec_distill.draft_type=eagle3",
        "algorithm.teacher.inference_backend=hf",
        "eval.extra_slices=[{path: /nowhere.pt}]",
    )

    with pytest.raises(ValueError, match="eval.extra_slices"):
        trainer.setup()


def test_setup_needs_the_weights_the_launcher_exports(harness):
    harness.weights_path.unlink()

    with pytest.raises(FileNotFoundError, match="teacher static weights"):
        harness.ready_trainer()


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def test_setup_connects_to_the_named_teachers_and_the_shared_store(harness):
    trainer = harness.ready_trainer()

    assert harness.cluster.ray_init == {
        "address": "auto",
        "namespace": TEACHER_RAY_NAMESPACE,
        "ignore_reinit_error": True,
    }
    assert len(trainer._teacher_ray_actors) == 2
    # No teacher lives in this process.
    assert trainer._teacher_engine is None
    assert trainer._teacher_model is None
    assert trainer._mooncake_master is None

    (store,) = harness.cluster.stores
    assert store.is_set_up
    assert store.config.master_server_address == "192.0.2.10:50051"
    assert store.config.protocol == "tcp"
    assert store.config.local_hostname
    assert store.config.max_seq_len == 512
    assert store.config.hidden_dim == HIDDEN
    # Draft ranks only read, so they do not take the teachers' segment size.
    assert store.config.global_segment_size == MooncakeConfig.parse_size("2GB")

    assert trainer._lm_head_weight.shape == (VOCAB, HIDDEN)
    assert trainer._embed_weight.shape == (VOCAB, HIDDEN)
    assert trainer._norm_weight.shape == (HIDDEN,)
    assert trainer._norm_eps == 1e-5


def test_draft_segment_size_follows_the_environment(harness, monkeypatch):
    monkeypatch.setenv("ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE", "1GB")

    harness.ready_trainer()

    (store,) = harness.cluster.stores
    assert store.config.global_segment_size == MooncakeConfig.parse_size("1GB")


def test_draft_ranks_on_one_node_take_one_rdma_device_each(harness, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "3")

    harness.ready_trainer("mooncake.device_name='mlx0, mlx1'")
    harness.ready_trainer("mooncake.device_name=mlx0")
    monkeypatch.delenv("LOCAL_RANK")
    harness.ready_trainer("mooncake.device_name='mlx0, mlx1'")

    assert [store.config.device_name for store in harness.cluster.stores] == [
        "mlx1",
        "mlx0",
        "mlx0, mlx1",
    ]


def test_dataset_options_reach_the_loader(harness, monkeypatch):
    from atomrl.data import dataset

    seen = {}

    def load_and_preprocess_dataset(**kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(
        dataset, "load_and_preprocess_dataset", load_and_preprocess_dataset
    )
    trainer = harness.trainer("dataset.thinking=false")
    trainer._tokenizer = harness.tokenizer

    trainer._load_dataset()

    assert seen["chat_template"] == "kimi-k3"
    assert seen["drop_overlong"] is True
    assert seen["thinking"] is False


def test_other_ranks_preprocess_after_rank_zero(harness, monkeypatch):
    events = []
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda outcome, src: events.append("broadcast"),
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    trainer = harness.trainer()
    trainer._tokenizer = harness.tokenizer
    trainer._is_distributed, trainer._rank = True, 1

    trainer._load_dataset()

    # The cache rank 0 wrote is read only once rank 0 has reported success.
    assert events == ["broadcast", "barrier"]
    assert len(trainer._preprocessed) == 16


def test_rank_zero_preprocessing_failure_stops_every_rank(harness, monkeypatch):
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    trainer = harness.trainer()
    trainer._is_distributed = True
    sent = []

    def fail():
        raise OSError("disk full")

    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda outcome, src: sent.append(list(outcome)),
    )
    with pytest.raises(RuntimeError, match="rank 0 dataset preprocessing failed"):
        trainer._preprocess_rank0_first(fail)
    assert sent == [["OSError: disk full"]]

    def receive(outcome, src):
        outcome[0] = sent[0][0]

    monkeypatch.setattr(torch.distributed, "broadcast_object_list", receive)
    trainer._rank = 1
    ran = []
    with pytest.raises(RuntimeError, match="OSError: disk full"):
        trainer._preprocess_rank0_first(lambda: ran.append(1))
    assert ran == []


def test_setup_builds_the_configured_dspark_draft_with_fp32_masters(harness):
    trainer = harness.ready_trainer()

    model = trainer._draft_model
    assert isinstance(model, DSparkModel)
    params = list(model.parameters())
    assert all(p.dtype == torch.bfloat16 for p in params)
    assert all(p.requires_grad for p in params)
    assert len(model.layers) == 2
    assert model.block_size == 3
    assert model.markov_head is not None
    assert model.confidence_head is not None
    # Every bf16 weight is updated through an fp32 master copy.
    assert len(trainer._optimizer.fp32_params) == len(params)
    assert trainer._optimizer.get_learning_rate() == pytest.approx(1e-2)


def test_draft_resume_refuses_a_checkpoint_that_leaves_weights_unset(harness):
    resume_dir = harness.tmp_path / "partial"
    resume_dir.mkdir()
    donor = harness.ready_trainer()._draft_model.state_dict()
    dropped = min(donor)
    del donor[dropped]
    torch.save({"model_state_dict": donor}, resume_dir / "checkpoint_7.pt")

    with pytest.raises(RuntimeError, match="at their initial value") as excinfo:
        harness.ready_trainer(
            "algorithm.draft.from_scratch=false",
            f"algorithm.draft.resume_from={resume_dir}",
        )

    assert dropped in str(excinfo.value)


def test_draft_resume_loads_a_complete_checkpoint(harness):
    resume_dir = harness.tmp_path / "complete"
    resume_dir.mkdir()
    donor = harness.ready_trainer()._draft_model.state_dict()
    donor = {name: torch.full_like(value, 0.25) for name, value in donor.items()}
    torch.save({"model_state_dict": donor}, resume_dir / "checkpoint_7.pt")

    trainer = harness.ready_trainer(
        "algorithm.draft.from_scratch=false",
        f"algorithm.draft.resume_from={resume_dir}",
    )

    assert all(bool((p == 0.25).all()) for p in trainer._draft_model.parameters())
    # The fp32 masters are what the optimizer steps, so they must follow.
    assert all(bool((p == 0.25).all()) for p in trainer._optimizer.fp32_params)


def test_draft_resume_refuses_a_directory_with_nothing_to_load(harness):
    empty_dir = harness.tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="resume_from"):
        harness.ready_trainer(
            "algorithm.draft.from_scratch=false",
            f"algorithm.draft.resume_from={empty_dir}",
        )


def test_draft_resume_reads_an_exported_dspark_directory(harness, monkeypatch):
    export_dir = harness.tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "model.safetensors").write_bytes(b"")
    calls = []

    def load_dspark_from_hf(model, path):
        calls.append((type(model).__name__, path))
        return 0

    from atomrl.models import dspark_hf_import

    monkeypatch.setattr(dspark_hf_import, "load_dspark_from_hf", load_dspark_from_hf)

    harness.ready_trainer(
        "algorithm.draft.from_scratch=false",
        f"algorithm.draft.resume_from={export_dir}",
    )

    # Not the Eagle3 key mapping, which would leave every DSpark weight unset.
    assert calls == [("DSparkModel", str(export_dir))]


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


def test_streaming_batches_mask_by_length_not_by_pad_id(harness):
    trainer = harness.ready_trainer()
    pad_id = harness.tokenizer.pad_token_id

    input_ids, attention_mask, loss_mask = trainer._get_batch_sequences(0)

    lengths = _row_lengths(trainer, range(4))
    assert len(set(lengths)) > 1
    assert input_ids.shape == (4, max(lengths))
    # The teacher trims each row to the mask's sum, so that sum has to be the
    # row's real length even though the pad id also occurs inside the rows.
    assert attention_mask.sum(dim=1).tolist() == lengths
    for row, length in enumerate(lengths):
        assert bool((input_ids[row, :length] == pad_id).any())
        assert attention_mask[row, :length].tolist() == [1] * length
        assert input_ids[row, length:].tolist() == [pad_id] * (max(lengths) - length)
        assert int(loss_mask[row, length:].sum()) == 0
        assert int(loss_mask[row].sum()) >= 1
        expected = torch.as_tensor(trainer._preprocessed[row]["input_ids"])
        assert torch.equal(input_ids[row, :length], expected.long())


def test_streaming_sampler_wraps_without_touching_the_eval_tail(harness):
    trainer = harness.ready_trainer(*EVAL_ON)
    rows = [torch.as_tensor(item["input_ids"]).long() for item in trainer._preprocessed]
    assert len(rows) == 16
    held_out = rows[12:]

    def batch_rows(step):
        input_ids, attention_mask, _ = trainer._get_batch_sequences(step)
        lengths = attention_mask.sum(dim=1).tolist()
        return [input_ids[i, :n] for i, n in enumerate(lengths)]

    seen = [row for step in range(6) for row in batch_rows(step)]

    assert not any(torch.equal(row, held) for row in seen for held in held_out)
    # Twelve trainable rows at four per step: step 3 starts the second pass.
    assert _same(batch_rows(3), batch_rows(0))
    assert _same(batch_rows(0), rows[0:4])
    assert _same(batch_rows(2), rows[8:12])


def test_classic_batches_keep_their_mask_and_their_sampler(harness):
    trainer = harness.trainer(
        f"{STREAMING}=null",
        "algorithm.spec_distill.draft_type=eagle3",
        "policy.train_global_batch_size=2",
        *EVAL_ON,
    )
    harness.tokenizer.pad_token = harness.tokenizer.eos_token
    trainer._tokenizer = harness.tokenizer
    pad_id = harness.tokenizer.pad_token_id
    trainer._preprocessed = [
        {"input_ids": [10, pad_id, 11, 12], "loss_mask": [0, 0, 1, 1]},
        {"input_ids": [20, 21], "loss_mask": [0, 1]},
        {"input_ids": [30, 31, 32], "loss_mask": [0, 1, 1]},
    ]

    input_ids, attention_mask, _ = trainer._get_batch_sequences(0)
    wrapped_ids, _, _ = trainer._get_batch_sequences(1)

    assert input_ids.tolist() == [[10, pad_id, 11, 12], [20, 21, pad_id, pad_id]]
    assert attention_mask.tolist() == [[1, 0, 1, 1], [1, 1, 0, 0]]
    # Step 1 wraps over all three rows, eval tail included, as it always has.
    assert wrapped_ids.tolist() == [[30, 31, 32, pad_id], [10, pad_id, 11, 12]]


# ---------------------------------------------------------------------------
# The training loop
# ---------------------------------------------------------------------------


def test_streaming_loop_trains_the_draft_in_dataset_order(harness):
    trainer = harness.ready_trainer()
    recorder = _Recorder()
    trainer.callbacks = [recorder]
    before = _weights(trainer)
    expected_batches = [trainer._get_batch_sequences(step) for step in range(3)]
    seen_by_step: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    train_step = trainer._train_step_dspark

    def spy(teacher_data, attention_mask, loss_mask, **kwargs):
        seen_by_step.append(
            (trainer.global_step, teacher_data["input_ids"], attention_mask, loss_mask)
        )
        return train_step(teacher_data, attention_mask, loss_mask, **kwargs)

    trainer._train_step_dspark = spy

    trainer.train()

    assert (recorder.began, recorder.ended) == (1, 1)
    assert recorder.steps == [0, 1, 2]

    # Whole batches go round-robin to the teachers, each batch once, in order.
    cluster = harness.cluster
    assert [(replica, batch) for replica, batch, *_ in cluster.submitted] == [
        (0, 0),
        (1, 1),
        (0, 2),
    ]
    for (_, _, sent_ids, sent_mask, sent_loss), expected in zip(
        cluster.submitted, expected_batches
    ):
        assert torch.equal(sent_ids, expected[0])
        assert torch.equal(sent_mask, expected[1])
        assert torch.equal(sent_loss, expected[2])

    # Each step trains on its own batch's rows, two per micro-batch, trimmed
    # to the micro-batch's longest row.
    assert [step for step, *_ in seen_by_step] == [0, 0, 1, 1, 2, 2]
    for call, (step, ids, attention_mask, loss_mask) in enumerate(seen_by_step):
        rows = slice((call % 2) * 2, (call % 2) * 2 + 2)
        batch_ids, batch_mask, batch_loss = expected_batches[step]
        width = int(batch_mask[rows].sum(dim=1).max())
        assert ids.shape == (2, width)
        assert torch.equal(attention_mask, batch_mask[rows, :width])
        assert torch.equal(loss_mask, batch_loss[rows, :width])
        assert int((loss_mask * (1 - attention_mask)).sum()) == 0
        real = attention_mask.bool()
        assert torch.equal(ids[real], batch_ids[rows, :width][real])
        # Past a row's end the teacher published nothing; it is zero padding.
        assert int(ids[~real].abs().sum()) == 0

    # Every row was taken out of the store exactly once.
    assert cluster.published == {}
    assert sorted(cluster.removed) == sorted(cluster.fetched)
    assert len(cluster.removed) == 12
    assert _live_fetchers() == []

    for metrics in recorder.metrics:
        assert math.isfinite(metrics["loss"])
        assert math.isfinite(metrics["ce_loss"])
        assert math.isfinite(metrics["grad_norm"]) and metrics["grad_norm"] > 0
        assert metrics["seq/max_len"] >= metrics["seq/row_max_len"] > 0
    assert [m["teacher/replica"] for m in recorder.metrics] == [0.0, 1.0, 0.0]

    # One optimizer step and one scheduler step per global batch.
    assert not _same(before, recorder.weights[0])
    assert not _same(recorder.weights[0], recorder.weights[1])
    assert not _same(recorder.weights[1], recorder.weights[2])
    assert recorder.schedule_epochs == [1, 2, 3]
    learning_rates = [m["lr"] for m in recorder.metrics]
    assert learning_rates[0] > learning_rates[1] > learning_rates[2]
    assert learning_rates[2] == pytest.approx(1e-3)
    assert trainer.last_metrics == recorder.metrics[-1]


def test_streaming_metrics_carry_the_simulated_acceptance_length(harness):
    trainer = harness.ready_trainer()
    recorder = _Recorder()
    trainer.callbacks = [recorder]

    trainer.train()

    for metrics in recorder.metrics:
        accepted = []
        while f"step_{len(accepted)}_acc" in metrics:
            accepted.append(metrics[f"step_{len(accepted)}_acc"])
        assert len(accepted) > 1
        expected = sum(math.prod(accepted[: k + 1]) for k in range(len(accepted)))
        assert metrics["simulated_acc_len"] == pytest.approx(expected)


def test_streaming_metrics_keep_a_nan_key_for_the_collective(harness, monkeypatch):
    trainer = harness.ready_trainer()
    train_step = trainer._train_step_dspark
    average = trainer._average_metrics_across_ranks
    reduced = []

    def with_nan(*args, **kwargs):
        return {**train_step(*args, **kwargs), "rank_local_nan": float("nan")}

    def check_totals(totals, counts):
        reduced.append((totals["rank_local_nan"], counts["rank_local_nan"]))
        return average(totals, counts)

    monkeypatch.setattr(trainer, "_train_step_dspark", with_nan)
    monkeypatch.setattr(trainer, "_average_metrics_across_ranks", check_totals)
    trainer.train()

    assert reduced == [(0.0, 0.0)] * 3


def test_streaming_loop_can_fetch_inline(harness, monkeypatch):
    monkeypatch.setenv("ATOMRL_DISAGG_PREFETCH", "0")

    def no_fetcher(trainer):
        raise AssertionError("the background fetcher must not be started")

    monkeypatch.setattr(spec_distill_trainer, "_DisaggRowFetcher", no_fetcher)
    trainer = harness.ready_trainer()
    recorder = _Recorder()
    trainer.callbacks = [recorder]

    trainer.train()

    assert recorder.steps == [0, 1, 2]
    assert harness.cluster.published == {}
    assert all(math.isfinite(m["loss"]) for m in recorder.metrics)


def test_streaming_loss_matches_the_per_chunk_denominator(harness, monkeypatch):
    forward = DSparkModel.forward
    matches = []

    def compared(self, *args, global_denominator=None, **kwargs):
        out = forward(self, *args, global_denominator=global_denominator, **kwargs)
        if global_denominator is not None:
            # The same anchors, with the denominator the model pools itself.
            with torch.no_grad():
                own = forward(self, *args, **kwargs)
            matches.append(torch.equal(out["total_loss"].detach(), own["total_loss"]))
        return out

    monkeypatch.setattr(DSparkModel, "forward", compared)
    trainer = harness.ready_trainer("policy.train_micro_batch_size=1")
    trainer.callbacks = []

    trainer.train()

    # Three steps of four rows, one row per micro-batch.
    assert matches == [True] * 12


def test_prefetched_and_inline_runs_train_identically(tmp_path, monkeypatch):
    finals = []
    for mode in ("1", "0"):
        run_dir = tmp_path / f"prefetch-{mode}"
        run_dir.mkdir()
        monkeypatch.setenv("ATOMRL_DISAGG_PREFETCH", mode)
        trainer = Harness(run_dir, monkeypatch).ready_trainer()
        trainer.callbacks = [_Recorder()]
        trainer.train()
        finals.append(_weights(trainer))

    assert _same(finals[0], finals[1])


def test_non_finite_grad_skips_update_but_advances_schedule(harness):
    harness.cluster.poisoned_batches = {0}
    trainer = harness.ready_trainer("num_training_steps=2")
    recorder = _Recorder()
    trainer.callbacks = [recorder]
    weights_before = _weights(trainer)
    masters_before = _masters(trainer)

    trainer.train()

    poisoned, healthy = recorder.metrics
    assert not math.isfinite(poisoned["grad_norm"])
    # The step was dropped whole: neither the weights nor their masters moved,
    # and no moment estimate was built from the bad gradient.
    assert _same(recorder.weights[0], weights_before)
    assert _same(recorder.masters[0], masters_before)
    # The schedule still counts the step, so the LR curve stays tied to the
    # global step rather than to the number of successful updates.
    assert recorder.schedule_epochs == [1, 2]
    assert poisoned["lr"] > healthy["lr"]

    assert math.isfinite(healthy["grad_norm"]) and healthy["grad_norm"] > 0
    assert math.isfinite(healthy["loss"])
    assert not _same(recorder.weights[1], weights_before)
    assert all(bool(torch.isfinite(p).all()) for p in recorder.weights[1])
    assert all(bool(torch.isfinite(p).all()) for p in recorder.masters[1])


def test_remote_teacher_failure_stops_training_with_its_error(harness):
    harness.cluster.failing_batches = {1}
    trainer = harness.ready_trainer()
    recorder = _Recorder()
    trainer.callbacks = [recorder]

    with pytest.raises(RuntimeError, match="remote ATOM teacher failed") as excinfo:
        trainer.train()

    assert "teacher exploded" in str(excinfo.value)
    # Step 1's manifest is collected before step 0 trains, so nothing trained.
    assert recorder.steps == []
    assert _live_fetchers() == []


def test_store_failure_on_the_fetch_thread_stops_training(harness):
    trainer = harness.ready_trainer()
    recorder = _Recorder()
    trainer.callbacks = [recorder]

    def load_rows(manifest, rows=None):
        raise ConnectionError("store unreachable")

    trainer._load_disagg_rows = load_rows

    with pytest.raises(ConnectionError, match="store unreachable"):
        trainer.train()

    assert recorder.steps == []
    assert _live_fetchers() == []


def test_train_dispatches_on_the_sequential_mode(harness, monkeypatch):
    calls = []
    monkeypatch.setattr(
        SpecDistillTrainer,
        "_streaming_disaggregated_train",
        lambda self: calls.append("streaming"),
    )

    harness.ready_trainer().train()
    assert calls == ["streaming"]

    classic = harness.trainer(
        f"{STREAMING}=null",
        "algorithm.spec_distill.draft_type=eagle3",
        "algorithm.teacher.inference_backend=hf",
        "num_training_steps=0",
    )
    classic._teacher_model = torch.nn.Identity()
    classic.train()
    assert calls == ["streaming"]


def test_excluded_paths_are_absent():
    for name in (
        "_batch_alternating_train",
        "_teacher_generate_sweep_rank0",
        "_get_batch_prompts",
        "_check_generate_mode_prerequisites",
        "_decode_batch_all_ranks",
        "_load_batch_from_disk",
        "_write_batch_to_disk",
        "_cleanup_round_cache",
        "_purge_stale_round_caches",
        "_plan_micro_batches",
        "_assert_allocator_returns_memory",
        "_build_generated_masks",
        "_teacher_extract_with_retry",
        "_log_gpu_memory_all_ranks",
        "_restart_teacher_engine",
        "_compensate_teacher_utilization",
        "_await_teacher_gpu_budget",
        "_setup_teacher_sglang",
    ):
        assert not hasattr(SpecDistillTrainer, name), name


def test_cleanup_closes_the_draft_side_store(harness):
    trainer = harness.ready_trainer()
    (store,) = harness.cluster.stores

    trainer.cleanup()

    assert store.closed
    assert trainer._disagg_mooncake_store is None


# ---------------------------------------------------------------------------
# Resuming
# ---------------------------------------------------------------------------


def _interrupted_run(harness) -> SpecDistillTrainer:
    """Train two of three steps, checkpoint, and stop."""
    trainer = harness.ready_trainer()
    trainer.callbacks = [
        _Recorder(),
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=2),
        _StopAfter(1),
    ]
    with pytest.raises(_StopAfter.Stopped):
        trainer.train()
    return trainer


def test_resumed_run_ends_where_an_uninterrupted_one_does(tmp_path, monkeypatch):
    straight_dir = tmp_path / "straight"
    straight_dir.mkdir()
    straight = Harness(straight_dir, monkeypatch).ready_trainer()
    straight.callbacks = [_Recorder()]
    straight.train()

    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    harness = Harness(resumed_dir, monkeypatch)
    interrupted = _interrupted_run(harness)
    saved_moments = _moments(interrupted)
    harness.cluster.submitted.clear()

    resumed = harness.ready_trainer("checkpointing.resume=true")

    assert resumed.global_step == 2
    assert _same(_weights(resumed), _weights(interrupted))
    assert _same(_masters(resumed), _masters(interrupted))
    assert _same(_moments(resumed), saved_moments)
    assert resumed._scheduler.last_epoch == 2
    assert resumed._optimizer.get_learning_rate() == pytest.approx(
        interrupted._optimizer.get_learning_rate()
    )

    recorder = _Recorder()
    resumed.callbacks = [recorder]
    resumed.train()

    # Only the missing step ran, on the batch that step would have had.
    assert recorder.steps == [2]
    assert [batch for _, batch, *_ in harness.cluster.submitted] == [2]
    assert _same(_weights(resumed), _weights(straight))
    assert _same(_masters(resumed), _masters(straight))


def test_dspark_resume_refuses_a_lumen_rl_checkpoint(harness):
    """Lumen-RL's layout: inner AdamW state, the fp32 masters as a separate
    list, and only the scheduler's epoch."""
    interrupted = _interrupted_run(harness)
    for stale in harness.checkpoint_dir.glob("checkpoint_*.pt"):
        stale.unlink()
    optimizer = interrupted._optimizer
    legacy_optimizer_state = optimizer.state_dict()
    del legacy_optimizer_state["_fp32_masters"]
    torch.save(
        {
            "step": 2,
            "state_dict": {
                "step": 2,
                "model_state_dict": interrupted._draft_model.state_dict(),
                "optimizer_state_dict": legacy_optimizer_state,
                "fp32_params": [p.data.clone() for p in optimizer.fp32_params],
                "scheduler_last_epoch": 2,
            },
        },
        harness.checkpoint_dir / "checkpoint_2.pt",
    )

    with pytest.raises(RuntimeError) as refused:
        harness.ready_trainer("checkpointing.resume=true")

    message = str(refused.value)
    assert "scheduler_state_dict" in message
    assert "rng_state" in message
    # Both overrides: from_scratch=true ignores resume_from.
    assert "algorithm.draft.from_scratch=false" in message
    assert "algorithm.draft.resume_from=" in message


def test_draft_resume_takes_the_highest_step(harness, tmp_path):
    shapes = harness.ready_trainer()._draft_model.state_dict()
    source = tmp_path / "earlier_run"
    for step, value in ((9500, 0.25), (10000, 0.5)):
        CheckpointManager.save(
            {
                "model_state_dict": {
                    k: torch.full_like(v, value) for k, v in shapes.items()
                }
            },
            source / f"checkpoint_{step}.pt",
            step=step,
        )

    trainer = harness.ready_trainer(
        "algorithm.draft.from_scratch=false", f"algorithm.draft.resume_from={source}"
    )

    for tensor in _weights(trainer) + _masters(trainer):
        assert torch.all(tensor == 0.5)


def test_eagle3_draft_resume_keeps_its_name_order_pick(tmp_path):
    for step in (9500, 10000):
        CheckpointManager.save({}, tmp_path / f"checkpoint_{step}.pt", step=step)
    pick = spec_distill_trainer._draft_resume_checkpoint

    assert pick(str(tmp_path), "dspark").endswith("checkpoint_10000.pt")
    for draft_type in ("eagle3", "dflash"):
        assert pick(str(tmp_path), draft_type).endswith("checkpoint_9500.pt")
    assert pick(str(tmp_path / "empty"), "eagle3") is None


def _rewrite_checkpoint(harness, edit) -> None:
    path = harness.checkpoint_dir / "checkpoint_2.pt"
    payload = CheckpointManager.load(path)
    edit(payload["state_dict"])
    torch.save(payload, path)


@pytest.mark.parametrize(
    ("drop", "named"),
    [
        (lambda state: state.pop("model_state_dict"), "model_state_dict"),
        (lambda state: state.pop("optimizer_state_dict"), "optimizer_state_dict"),
        (
            lambda state: state["optimizer_state_dict"].pop("_fp32_masters"),
            "optimizer_state_dict._fp32_masters",
        ),
        (lambda state: state.pop("scheduler_state_dict"), "scheduler_state_dict"),
        (lambda state: state.pop("rng_state"), "rng_state"),
    ],
)
def test_dspark_resume_names_what_a_checkpoint_lacks(harness, drop, named):
    _interrupted_run(harness)
    _rewrite_checkpoint(harness, drop)

    with pytest.raises(RuntimeError, match="is missing") as refused:
        harness.ready_trainer("checkpointing.resume=true")

    assert named in str(refused.value)


def test_dspark_resume_refuses_a_model_with_other_keys(harness):
    _interrupted_run(harness)

    def add_key(state):
        state["model_state_dict"]["stray.weight"] = torch.zeros(1)

    _rewrite_checkpoint(harness, add_key)

    with pytest.raises(RuntimeError, match="stray.weight"):
        harness.ready_trainer("checkpointing.resume=true")


def test_missing_resume_state_checks_the_distributed_layout():
    complete = {
        "model_state_dict": {"w": torch.zeros(1)},
        "optimizer_state_dict": {"state": {0: {}}},
        "optimizer_state_format": "fp32_master_dcp",
        "fp32_params": [torch.zeros(1)],
        "scheduler_state_dict": {"last_epoch": 2},
        "rng_state": {"version": 1},
    }
    missing = spec_distill_trainer._missing_resume_state

    assert missing(complete, distributed=True) == []
    without_format = {
        k: v for k, v in complete.items() if k != "optimizer_state_format"
    }
    assert missing(without_format, distributed=True) == ["optimizer_state_format"]
    without_masters = {k: v for k, v in complete.items() if k != "fp32_params"}
    assert missing(without_masters, distributed=True) == ["fp32_params"]


def test_eagle3_resume_stays_lenient(tmp_path):
    model = torch.nn.Linear(2, 2)
    saved = {k: torch.full_like(v, 3.0) for k, v in model.state_dict().items()}
    CheckpointManager.save(
        {"step": 4, "model_state_dict": saved}, tmp_path / "checkpoint_4.pt", step=4
    )
    trainer = SpecDistillTrainer.__new__(SpecDistillTrainer)
    trainer._disaggregated = False
    trainer._rank = 0
    trainer._draft_model = model
    trainer._optimizer = None
    trainer._pending_rng_state = None
    trainer.global_step = 0

    trainer._resume_from_checkpoint(str(tmp_path))

    assert trainer.global_step == 4
    assert torch.equal(model.weight, saved["weight"])
    assert trainer._pending_rng_state is None


# ---------------------------------------------------------------------------
# Randomness
# ---------------------------------------------------------------------------


def _draws() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.random()), torch.rand(4)


def _same_draws(left, right) -> bool:
    return (
        left[0] == right[0] and left[1] == right[1] and torch.equal(left[2], right[2])
    )


def _scramble_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def test_dspark_setup_seeds_every_rng_from_config(tmp_path, monkeypatch):
    runs = []
    for outside_seed in (1, 2):
        run_dir = tmp_path / str(outside_seed)
        run_dir.mkdir()
        harness = Harness(run_dir, monkeypatch)
        _scramble_rngs(outside_seed)
        trainer = harness.ready_trainer("seed=7")
        runs.append((_weights(trainer), _draws()))

    (weights_a, draws_a), (weights_b, draws_b) = runs
    assert _same(weights_a, weights_b)
    assert _same_draws(draws_a, draws_b)


def test_dspark_checkpoint_carries_rng_state_and_resume_restores_it(harness):
    _interrupted_run(harness)
    saved = CheckpointManager.load(harness.checkpoint_dir / "checkpoint_2.pt")
    rng_state = saved["state_dict"]["rng_state"]
    assert rng_state["world_size"] == 1
    restore_distributed_rng_state(rng_state, rank=0, world_size=1)
    expected = _draws()

    _scramble_rngs(123)
    harness.ready_trainer("checkpointing.resume=true")

    assert _same_draws(_draws(), expected)


def test_resumed_run_continues_the_random_stream(tmp_path, monkeypatch):
    # Unlike _Recorder, nothing here reseeds, so the last step's anchors come
    # from wherever the earlier steps left the global generator.
    def callbacks(checkpoint_dir, *extra):
        return [
            CheckpointCallback(str(checkpoint_dir), save_interval=2),
            EvalCallback(interval=1),
            *extra,
        ]

    straight_dir = tmp_path / "straight"
    straight_dir.mkdir()
    straight_harness = Harness(straight_dir, monkeypatch)
    straight = straight_harness.ready_trainer(*EVAL_ON)
    straight.callbacks = callbacks(straight_harness.checkpoint_dir)
    straight.train()

    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    harness = Harness(resumed_dir, monkeypatch)
    interrupted = harness.ready_trainer(*EVAL_ON)
    interrupted.callbacks = callbacks(harness.checkpoint_dir, _StopAfter(1))
    with pytest.raises(_StopAfter.Stopped):
        interrupted.train()

    _scramble_rngs(123)
    resumed = harness.ready_trainer(*EVAL_ON, "checkpointing.resume=true")
    resumed.callbacks = callbacks(harness.checkpoint_dir)
    resumed.train()

    assert resumed.global_step == straight.global_step
    assert _same(_weights(resumed), _weights(straight))
    assert _same(_masters(resumed), _masters(straight))


def test_eagle3_trainer_adds_no_checkpoint_state():
    trainer = SpecDistillTrainer.__new__(SpecDistillTrainer)
    trainer._disaggregated = False

    assert trainer.checkpoint_extra_state() == {}


def test_dspark_validation_does_not_move_the_training_rngs(harness):
    trainer = harness.ready_trainer(*EVAL_ON)
    before = capture_rng_state()
    expected = _draws()
    restore_rng_state(before)

    trainer.run_validation()

    assert _same_draws(_draws(), expected)


# ---------------------------------------------------------------------------
# The end of a run
# ---------------------------------------------------------------------------


def _count_validations(trainer) -> list[dict[str, float]]:
    results = []
    validate = trainer.run_validation

    def counted():
        results.append(validate())
        return results[-1]

    trainer.run_validation = counted
    return results


def _saved_steps(monkeypatch) -> list[int]:
    steps = []
    save = CheckpointManager.save

    def recorded(state_dict, path, step):
        steps.append(step)
        save(state_dict, path, step)

    monkeypatch.setattr(CheckpointManager, "save", staticmethod(recorded))
    return steps


def test_streaming_run_saves_and_evaluates_its_last_step(harness):
    trainer = harness.ready_trainer(*EVAL_ON)
    trainer.callbacks = [
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=2),
        EvalCallback(interval=3),
    ]
    validations = _count_validations(trainer)

    trainer.train()

    assert sorted(p.name for p in harness.checkpoint_dir.glob("checkpoint_*.pt")) == [
        "checkpoint_2.pt",
        "checkpoint_3.pt",
    ]
    last = CheckpointManager.load(harness.checkpoint_dir / "checkpoint_3.pt")
    assert last["state_dict"]["rng_state"]["world_size"] == 1
    # Once after the first step, once after the last.
    assert len(validations) == 2
    assert set(validations[-1]) <= set(trainer.last_metrics)


@pytest.mark.parametrize(("final_step", "owed"), [(6, 0), (7, 1)])
def test_a_completed_step_schedule_owes_an_eval_off_its_interval(final_step, owed):
    trainer = SpecDistillTrainer.__new__(SpecDistillTrainer)
    trainer._rank = 0
    trainer.last_metrics = {}
    trainer.callbacks = [EvalCallback(interval=3, interval_on_completed_steps=True)]
    calls = []
    trainer.run_validation = lambda: calls.append(None) or {}

    trainer._finalize_periodic_artifacts(final_step)

    assert len(calls) == owed


def test_a_completed_step_schedule_evaluates_its_last_step_once(harness):
    trainer = harness.ready_trainer(*EVAL_ON)
    trainer.callbacks = [EvalCallback(interval=3, interval_on_completed_steps=True)]
    validations = _count_validations(trainer)

    trainer.train()

    assert len(validations) == 1


def test_streaming_run_does_not_save_its_last_step_twice(harness, monkeypatch):
    trainer = harness.ready_trainer("num_training_steps=4")
    trainer.callbacks = [
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=2)
    ]
    saved = _saved_steps(monkeypatch)

    trainer.train()

    assert saved == [2, 4]


def test_a_failing_final_eval_keeps_the_last_checkpoint(harness):
    trainer = harness.ready_trainer(*EVAL_ON)
    trainer.callbacks = [
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=2),
        EvalCallback(interval=3),
    ]
    validate = trainer.run_validation
    calls = []

    def fails_after_the_first():
        calls.append(None)
        if len(calls) > 1:
            raise RuntimeError("eval failed")
        return validate()

    trainer.run_validation = fails_after_the_first

    with pytest.raises(RuntimeError, match="eval failed"):
        trainer.train()

    assert len(calls) == 2
    assert (harness.checkpoint_dir / "checkpoint_3.pt").exists()


def test_resume_after_the_last_step_adds_nothing(harness, monkeypatch):
    trainer = harness.ready_trainer(*EVAL_ON)
    trainer.callbacks = [
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=2)
    ]
    trainer.train()

    resumed = harness.ready_trainer(*EVAL_ON, "checkpointing.resume=true")
    # interval=3 leaves an eval owed after the last step, so only the guard
    # for a finished run keeps it from running.
    resumed.callbacks = [
        CheckpointCallback(str(harness.checkpoint_dir), save_interval=2),
        EvalCallback(interval=3),
    ]
    validations = _count_validations(resumed)
    saved = _saved_steps(monkeypatch)

    resumed.train()

    assert resumed.global_step == 3
    assert saved == []
    assert validations == []


# ---------------------------------------------------------------------------
# MXFP4
# ---------------------------------------------------------------------------

MXFP4_ON = (
    "quantization.training.mxfp4=true",
    "quantization.training.lumen_linear=false",
)


def _mxfp4_without_lumen(monkeypatch) -> None:
    monkeypatch.setattr(
        mxfp4_training, "setup_mxfp4_training", lambda model, _: (object(), model)
    )


def _recorded_invalidations(monkeypatch) -> list[torch.nn.Module]:
    invalidated = []
    monkeypatch.setattr(
        "atomrl.lumen.mxfp4_policy.invalidate_mxfp4_weight_caches",
        lambda model: invalidated.append(model) or 0,
    )
    return invalidated


def test_mxfp4_setup_failure_stops_setup(harness, monkeypatch):
    def unavailable(model, training_quant):
        raise ImportError("no AITER")

    monkeypatch.setattr(mxfp4_training, "setup_mxfp4_training", unavailable)

    with pytest.raises(ImportError, match="no AITER"):
        harness.ready_trainer(*MXFP4_ON)


def test_optimizer_steps_drop_the_mxfp4_weight_cache(harness, monkeypatch):
    _mxfp4_without_lumen(monkeypatch)
    trainer = harness.ready_trainer(*MXFP4_ON)
    trainer.callbacks = []
    linears = [
        m for m in trainer._draft_model.modules() if isinstance(m, torch.nn.Linear)
    ]
    assert linears

    def cached() -> bool:
        return any(hasattr(m, "_mxfp4_w_cache") for m in linears)

    stepped = []
    cached_at_next_forward = []
    step = trainer._optimizer.step_with_grad_norm

    def recorded_step(*args, **kwargs):
        stepped.append(True)
        return step(*args, **kwargs)

    def fill_caches(module, args):
        if len(cached_at_next_forward) < len(stepped):
            cached_at_next_forward.append(cached())
        for linear in linears:
            linear._mxfp4_w_cache = "fp4 weights of the previous step"

    trainer._optimizer.step_with_grad_norm = recorded_step
    trainer._draft_model.register_forward_pre_hook(fill_caches)

    trainer.train()

    assert len(stepped) == 3
    assert cached_at_next_forward == [False, False]
    assert not cached()


def test_dspark_resume_drops_the_mxfp4_weight_cache(harness, monkeypatch):
    _interrupted_run(harness)
    _mxfp4_without_lumen(monkeypatch)
    invalidated = _recorded_invalidations(monkeypatch)

    resumed = harness.ready_trainer(*MXFP4_ON, "checkpointing.resume=true")

    assert resumed.global_step == 2
    assert invalidated == [resumed._draft_model]


def test_bf16_runs_do_not_touch_the_mxfp4_cache(harness, monkeypatch):
    invalidated = _recorded_invalidations(monkeypatch)
    trainer = harness.ready_trainer()
    trainer.callbacks = []

    trainer.train()

    assert trainer._invalidate_mxfp4_weight_caches() == 0
    assert invalidated == []


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_validation_runs_on_teacher_outputs_cached_at_setup(harness):
    trainer = harness.ready_trainer(*EVAL_ON)
    cluster = harness.cluster
    tail = [
        torch.as_tensor(item["input_ids"]).long() for item in trainer._preprocessed[12:]
    ]

    # Setup sent the held-out tail to one teacher, under ids that cannot
    # collide with a training batch, and took every row back out of the store.
    assert [(replica, batch) for replica, batch, *_ in cluster.submitted] == [
        (0, -1),
        (0, -2),
    ]
    sent = [
        ids[row, : int(mask[row].sum())]
        for _, _, ids, mask, _ in cluster.submitted
        for row in range(ids.shape[0])
    ]
    assert _same(sent, tail)
    assert cluster.published == {}
    cluster.submitted.clear()
    weights = _weights(trainer)

    torch.manual_seed(0)
    metrics = trainer.run_validation()

    assert math.isfinite(metrics["eval/loss"]) and metrics["eval/loss"] > 0
    assert 0.0 <= metrics["eval/simulated_acc_len"] <= 3.0
    assert {"eval/step_0_loss", "eval/step_0_acc", "eval/step_2_acc"} <= set(metrics)
    assert all(key.startswith("eval/") for key in metrics)
    # Validation neither asks the teachers for anything nor trains.
    assert cluster.submitted == []
    assert _same(_weights(trainer), weights)
    assert trainer._draft_model.training


def test_eval_rows_must_fill_whole_micro_batches(harness):
    with pytest.raises(ValueError, match="multiple of"):
        harness.ready_trainer("eval.enabled=true", "eval.num_samples=3")


def _write_eval_slice(harness, name: str) -> str:
    rows = []
    for index in range(2):
        ids = torch.tensor(
            harness.tokenizer.encode(
                harness.tokenizer.apply_chat_template(
                    conversation("fixed", "b" * (index + 2)),
                    tokenize=False,
                    thinking=True,
                    add_generation_prompt=False,
                )
            )
        )
        loss_mask = torch.zeros(len(ids), dtype=torch.long)
        loss_mask[-6:] = 1
        rows.append({"input_ids": ids, "loss_mask": loss_mask})
    path = harness.tmp_path / name
    torch.save({"rows": rows, "meta": {"dataset": "fixed", "params": "n=2"}}, path)
    return str(path)


def test_extra_eval_slices_report_under_their_own_prefix(harness):
    path = _write_eval_slice(harness, "fixed.pt")

    trainer = harness.ready_trainer(
        *EVAL_ON, f"eval.extra_slices=[{{path: {path}, prefix: eval_fixed}}]"
    )
    torch.manual_seed(0)
    metrics = trainer.run_validation()

    assert math.isfinite(metrics["eval/loss"])
    assert math.isfinite(metrics["eval_fixed/loss"])
    assert "eval_fixed/simulated_acc_len" in metrics
    assert [batch for _, batch, *_ in harness.cluster.submitted] == [-1, -2, -3]


def test_extra_eval_slices_need_distinct_prefixes(harness):
    path = _write_eval_slice(harness, "fixed.pt")

    with pytest.raises(ValueError, match="prefix 'eval'"):
        harness.ready_trainer(
            *EVAL_ON, f"eval.extra_slices=[{{path: {path}, prefix: eval}}]"
        )


# ---------------------------------------------------------------------------
# Rows in and out of the store
# ---------------------------------------------------------------------------


def _manifest(harness, trainer, batch_id: int = 0):
    input_ids, attention_mask, loss_mask = trainer._get_batch_sequences(batch_id)
    ref = trainer._teacher_ray_actors[0].process_prefill_batch.remote(
        batch_id, input_ids, attention_mask, loss_mask
    )
    return ref.result()


def test_each_rank_fetches_its_own_stride_of_rows(harness):
    trainer = harness.ready_trainer()
    manifest = _manifest(harness, trainer)
    keys = manifest["mooncake_keys"]
    trainer._rank, trainer._world_size = 1, 2

    fetched, attention_mask, loss_mask = trainer._load_disagg_rows(manifest)

    assert harness.cluster.fetched == [keys[1], keys[3]]
    assert harness.cluster.removed == [keys[1], keys[3]]
    assert sorted(harness.cluster.published) == sorted([keys[0], keys[2]])
    assert torch.equal(attention_mask, manifest["attention_mask"][[1, 3]])
    assert torch.equal(loss_mask, manifest["loss_mask"][[1, 3]])
    # Rows arrive at their own length, not padded to the batch width.
    assert [len(row["input_ids"]) for row in fetched] == [
        manifest["sequence_lengths"][1],
        manifest["sequence_lengths"][3],
    ]
    assert fetched[0]["hidden_states"].shape[1] == AUX_LAYERS * HIDDEN
    assert fetched[0]["last_hidden_states"].shape[1] == HIDDEN


def test_balanced_rows_train_every_row_once(harness, monkeypatch):
    trainer = harness.ready_trainer("algorithm.spec_distill.balance_disagg_rows=true")
    manifest = _manifest(harness, trainer)
    keys = manifest["mooncake_keys"]
    balance = spec_distill_trainer._balanced_disagg_rows
    assigned = []

    def recorded(lengths, world_size, rank):
        assigned.append(balance(lengths, world_size, rank))
        return assigned[-1]

    monkeypatch.setattr(spec_distill_trainer, "_balanced_disagg_rows", recorded)
    trainer._world_size = 2
    for rank in range(2):
        trainer._rank = rank
        trainer._load_disagg_rows(manifest)

    assert len(assigned) == 2
    assert harness.cluster.fetched == [keys[row] for rows in assigned for row in rows]
    assert sorted(harness.cluster.removed) == sorted(keys)


def test_the_teacher_contract_is_logged_once(harness, caplog):
    trainer = harness.ready_trainer()

    with caplog.at_level("INFO", logger=spec_distill_trainer.logger.name):
        trainer._load_disagg_rows(_manifest(harness, trainer, batch_id=0))
        trainer._load_disagg_rows(_manifest(harness, trainer, batch_id=1))

    assert len([r for r in caplog.records if "contract" in r.getMessage()]) == 1


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("aux_layer_ids", [1, 4], "[1, 3]"),
        ("aux_layer_ids", None, "[1, 3]"),
        ("num_aux_layers", 3, "2"),
        ("hidden_dim", 48, str(HIDDEN)),
    ],
)
def test_a_teacher_that_breaks_the_contract_is_refused(harness, field, value, expected):
    trainer = harness.ready_trainer()
    manifest = _manifest(harness, trainer)
    manifest[field] = value

    with pytest.raises(RuntimeError, match="contract") as refused:
        trainer._load_disagg_rows(manifest)

    message = str(refused.value)
    assert f"{field}: expected {expected}, got {value}" in message
    assert harness.cluster.fetched == []


def test_aux_layer_ids_that_disagree_with_num_target_layers_are_refused(harness):
    trainer = harness.ready_trainer()
    trainer.config.algorithm.spec_distill.aux_hidden_state_layer_ids = [1, 3, 5]
    manifest = _manifest(harness, trainer)
    manifest["aux_layer_ids"] = [1, 3, 5]

    with pytest.raises(RuntimeError, match="len\\(aux_layer_ids\\): expected 2, got 3"):
        trainer._load_disagg_rows(manifest)


def test_unset_aux_layer_ids_leave_the_teacher_its_pick_but_not_its_count(harness):
    trainer = harness.ready_trainer()
    trainer.config.algorithm.spec_distill.aux_hidden_state_layer_ids = None
    manifest = _manifest(harness, trainer)
    manifest["aux_layer_ids"] = [5, 9]
    trainer._load_disagg_rows(manifest)

    manifest["num_aux_layers"] = 3
    with pytest.raises(RuntimeError, match="num_aux_layers: expected 2, got 3"):
        trainer._load_disagg_rows(manifest)


def test_a_teacher_with_another_cache_dtype_is_refused(harness):
    trainer = harness.ready_trainer()
    trainer.config.algorithm.teacher.atom = {
        "kv_cache_dtype": "fp8",
        "extra_args": {"index_cache_dtype": "fp8"},
    }
    manifest = _manifest(harness, trainer)
    manifest["kv_cache_dtype"] = "fp8"

    with pytest.raises(RuntimeError) as refused:
        trainer._load_disagg_rows(manifest)

    message = str(refused.value)
    assert "index_cache_dtype: expected 'fp8', got None" in message
    assert "kv_cache_dtype" not in message

    manifest["index_cache_dtype"] = "fp8"
    trainer._load_disagg_rows(manifest)


def test_rows_that_do_not_divide_among_the_ranks_are_refused(harness):
    trainer = harness.ready_trainer()
    manifest = _manifest(harness, trainer)
    trainer._world_size = 3

    with pytest.raises(ValueError, match="divisible by"):
        trainer._load_disagg_rows(manifest)

    assert harness.cluster.fetched == []


def test_a_manifest_for_other_rows_is_refused(harness):
    trainer = harness.ready_trainer()
    manifest = _manifest(harness, trainer)
    manifest["sequence_lengths"][2] -= 1

    with pytest.raises(ValueError, match="does not match the batch") as excinfo:
        trainer._load_disagg_rows(manifest)

    assert manifest["mooncake_keys"][2] in str(excinfo.value)


def test_the_draft_store_checks_the_size_of_what_it_reads(harness):
    """The manifest only says what was sent; the store sees what was stored."""
    trainer = harness.ready_trainer()

    assert trainer._disagg_mooncake_store.verify_object_sizes is True


def _row(length: int, fill: float) -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.full((length, AUX_LAYERS * HIDDEN), fill),
        "input_ids": torch.arange(1, length + 1),
        "last_hidden_states": torch.full((length, HIDDEN), fill),
    }


def test_collate_disagg_rows_pads_and_masks():
    rows = [_row(3, 1.0), _row(5, 2.0), _row(2, 3.0)]

    batch = SpecDistillTrainer._collate_disagg_rows(rows)

    assert set(batch) == {"hidden_states", "input_ids", "last_hidden_states"}
    assert batch["hidden_states"].shape == (3, 5, AUX_LAYERS * HIDDEN)
    assert batch["last_hidden_states"].shape == (3, 5, HIDDEN)
    assert batch["input_ids"].tolist() == [
        [1, 2, 3, 0, 0],
        [1, 2, 3, 4, 5],
        [1, 2, 0, 0, 0],
    ]
    for index, (length, fill) in enumerate([(3, 1.0), (5, 2.0), (2, 3.0)]):
        for name in ("hidden_states", "last_hidden_states"):
            assert bool((batch[name][index, :length] == fill).all())
            assert bool((batch[name][index, length:] == 0).all())

    wider = SpecDistillTrainer._collate_disagg_rows(rows, width=7)
    assert wider["input_ids"].shape == (3, 7)
    assert int(wider["input_ids"][:, 5:].sum()) == 0


def test_collate_disagg_rows_does_not_copy_a_lone_row():
    row = _row(4, 1.0)

    batch = SpecDistillTrainer._collate_disagg_rows([row])

    assert batch["hidden_states"].shape == (1, 4, AUX_LAYERS * HIDDEN)
    assert batch["hidden_states"].data_ptr() == row["hidden_states"].data_ptr()


def test_collate_disagg_rows_rejects_what_it_cannot_stack():
    with pytest.raises(ValueError, match="no rows"):
        SpecDistillTrainer._collate_disagg_rows([])
    with pytest.raises(ValueError, match="exceeds width"):
        SpecDistillTrainer._collate_disagg_rows([_row(4, 1.0)], width=3)


def test_out_of_range_ids_in_padding_are_neutralised(harness):
    trainer = harness.trainer()
    input_ids = torch.tensor([[5, 6, VOCAB + 9], [7, 8, 9]])
    attention_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])

    cleaned = trainer._sanitize_token_ids(input_ids, VOCAB, attention_mask)

    assert cleaned.tolist() == [[5, 6, 0], [7, 8, 9]]
    assert input_ids[0, 2] == VOCAB + 9


def test_out_of_range_ids_at_real_positions_are_refused(harness):
    trainer = harness.trainer()
    input_ids = torch.tensor([[5, VOCAB, 6], [7, -1, 9]])
    attention_mask = torch.ones(2, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="out of range") as excinfo:
        trainer._sanitize_token_ids(input_ids, VOCAB, attention_mask)

    assert f"(0, 1, {VOCAB}, 3)" in str(excinfo.value)


def test_in_range_ids_pass_through_untouched(harness):
    trainer = harness.trainer()
    input_ids = torch.tensor([[0, VOCAB - 1]])

    assert trainer._sanitize_token_ids(input_ids, VOCAB, torch.ones(1, 2)) is input_ids
