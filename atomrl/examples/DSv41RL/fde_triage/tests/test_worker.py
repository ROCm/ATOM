# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What an actor does before the first step and after the last, with a stand-in engine."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

pytest.importorskip("atomrl.workers.actor_worker")
mpu = pytest.importorskip("megatron.core.parallel_state")

from label_sft.worker import LabelSFTActorWorker

EXPERT = "layers.0.ffn.experts.{}.w1.weight"


def worker(monkeypatch, rank, tensors, lora=None, stages=1):
    monkeypatch.setattr(mpu, "get_expert_model_parallel_rank", lambda: rank % 2)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: stages)
    w = LabelSFTActorWorker.__new__(LabelSFTActorWorker)
    w.rank = rank
    w._engine = SimpleNamespace(
        module=SimpleNamespace(stage=SimpleNamespace(lora_spec=lora)),
        get_local_sync_tensors=lambda: tensors,
    )
    return w


def test_full_parameters_are_saved_once_over_the_ranks(tmp_path, monkeypatch) -> None:
    dense = ("layers.0.attn.wo.weight", torch.ones(2, 2))
    for rank in (0, 1):
        own = (EXPERT.format(rank), torch.full((2, 2), float(rank)))
        done = worker(monkeypatch, rank, [dense, own]).save_trained_weights(
            str(tmp_path), 88
        )
        assert done == {"tensors": 2 - rank, "bytes": 16 * (2 - rank)}
    held = [json.loads((tmp_path / f"rank0{r}.json").read_text()) for r in (0, 1)]
    assert [sorted(h) for h in held] == [
        sorted([dense[0], EXPERT.format(0)]),
        [EXPERT.format(1)],
    ]
    with safe_open(tmp_path / "rank01-000.safetensors", "pt") as f:
        assert f.metadata()["step"] == "88"
        assert f.get_tensor(EXPERT.format(1)).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert not list(tmp_path.glob("*.tmp"))


def test_an_adapter_is_one_file_from_rank_0(tmp_path, monkeypatch) -> None:
    lora = SimpleNamespace(rank=32, alpha=32.0, merge=False)
    tensors = [("layers.20.attn.wo_b.lora_A.weight", torch.ones(1, 2))]
    out = tmp_path / "adapter"
    done = worker(monkeypatch, 1, tensors, lora).save_trained_weights(str(out), 88)
    assert done == {"tensors": 0, "bytes": 0} and not out.exists()
    done = worker(monkeypatch, 0, tensors, lora).save_trained_weights(str(out), 88)
    assert done == {"tensors": 1, "bytes": 8}
    with safe_open(out / "adapter.safetensors", "pt") as f:
        assert f.metadata() == {"rank": "32", "alpha": "32", "step": "88"}
        assert list(f.keys()) == [tensors[0][0]]
    with pytest.raises(ValueError, match="one pipeline stage"):
        worker(monkeypatch, 0, tensors, lora, stages=2).save_trained_weights(
            str(out), 88
        )


def test_the_first_rank_of_a_node_drops_the_models_pages(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (tmp_path / "a.safetensors").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"y")
    for rank, files in ((8, 2), (9, 0)):
        w = worker(monkeypatch, rank, [])
        w._first_rank_per_host = lambda: {0, 8}
        assert w.prepare_training(str(tmp_path), 0.93) == {"files_dropped": files}


def test_the_optimizers_files_go_after_the_last_step(monkeypatch) -> None:
    w, closed = worker(monkeypatch, 0, []), []
    assert w.drop_optimizer_state() is False
    w._engine._streamed_adam = SimpleNamespace(close=lambda: closed.append(1))
    assert w.drop_optimizer_state() is True and closed == [1]
