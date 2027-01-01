# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL's own training loop on label rows, with stand-ins for the actors only."""

import json
import logging

import pytest
import torch
from conftest import RECIPE, SAMPLE
from label_sft import rows

pytest.importorskip("ray")
pytest.importorskip("datasets")
rl = pytest.importorskip("atomrl.trainer.rl_trainer")

from atomrl.core.config import load_config
from atomrl.core.protocol import DataProto
from atomrl.core.registry import ALGORITHM_REGISTRY

CONFIGS = sorted((RECIPE / "configs").glob("*.yaml"))


class Actors:
    """The actor group of both layouts: 8 data shards; the last 8 ranks report."""

    def __init__(self, n: int) -> None:
        self.num_workers = n
        self.dp_rank_mapping = [i % 8 for i in range(n)]
        self._collect_mask = [i >= n - 8 for i in range(n)]
        self.calls, self.shards = [], []

    def execute_all_sync(self, name, *args, **kwargs):
        if name not in ("reset_memory_stats", "get_memory_stats"):
            self.calls.append((name, *args))
        if name == "save_trained_weights":
            return [{"tensors": 1, "bytes": 1}] * self.num_workers
        return [{} for _ in range(self.num_workers)]

    def dispatch_and_call(self, name, req, **kwargs):
        self.calls.append((name,))
        shape = tuple(req["input_ids"].shape)  # as the engine: one column of padding
        logp = -torch.rand(shape)
        return DataProto(
            tensors={"log_probs": logp, "entropy": torch.zeros(shape)}, meta={}
        )

    def call_single_async(self, i, name, chunk):
        if i == 0:
            self.calls.append((name,))
        if self._collect_mask[i]:
            self.shards.append(chunk)
        return {"grad_norm": 0.0, "lr": 0.0, "loss": 0.0}


@pytest.fixture
def make(tmp_path, tokenizer_dir, monkeypatch):
    """A trainer as setup() leaves it, on a training file of `lines`."""
    import ray
    from atomrl.trainer.callbacks import LoggingCallback
    from label_sft.trainer import LabelSFTTrainer

    monkeypatch.setattr(ray, "get", lambda x: x)
    monkeypatch.setattr(ray, "put", lambda x: x)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

    def build(path, source=SAMPLE, *overrides):
        from test_rows_and_data import prepare

        done = prepare(source, tmp_path / "t.parquet")
        assert done.returncode == 0, done.stderr
        cfg = load_config(
            path, [f"reward.dataset={tmp_path / 't.parquet'}", *overrides]
        )
        cfg.policy.model_name = tokenizer_dir
        t = LabelSFTTrainer(cfg)

        def controller():  # _setup_ray_controller without Ray and the actors
            t._actor_wg = Actors(cfg.controller.ray.actor.num_workers)
            t._rollout_wg = t._ref_wg = None
            t._actor_dp_size, t._resume_step = 8, 0
            t._setup_ray_rollout_engine(cfg.policy.model_name)
            t._load_dataset()

        t._setup_ray_controller = controller
        t.callbacks = [LoggingCallback()]
        t.setup()
        return t

    return build


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_two_steps_train_the_labels_and_save(path, make, monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("LABEL_SFT_SAVE_DIR", "/w")
    t = make(path, SAMPLE, "num_training_steps=2")
    wg = t._actor_wg
    t.train()
    names = [c[0] for c in wg.calls]
    step = ["compute_log_probs", "update_policy"]
    assert names == [
        "prepare_training",
        *step,
        *step,
        "save_trained_weights",
        "drop_optimizer_state",
    ]
    assert wg.calls[-2] == ("save_trained_weights", "/w", 2)
    assert len(wg.shards) == 2 * 8
    labels = []
    for chunk in wg.shards:
        assert chunk.batch_size == 4
        assert torch.equal(chunk["advantages"], torch.ones(4))
        # Column t of the mask is token t + 1.
        for ids, mask in zip(chunk["input_ids"][:, 1:], chunk["response_mask"]):
            at = mask.nonzero().squeeze(-1).tolist()
            assert at == list(range(len(ids) - len(at), len(ids)))
            labels.append(t._tokenizer.decode(ids[at]))
            text = t._tokenizer.decode(ids)
            assert text.endswith(rows.PREFIX + labels[-1])
    # 5 of the 6 sample rows have one right label; 64 rows go round them in the shuffled order.
    order = [r[2] for r in t._label_rows]
    assert len(order) == 5
    assert sorted(labels) == sorted(order[i % 5] for i in range(64))
    logged = [r.message for r in caplog.records if "label_sft/nll=" in r.message]
    assert len(logged) == 2 and logged[1].startswith("step=2 ")
    tokens = sum(int(c["response_mask"].sum()) for c in wg.shards[:8])
    assert f"label_sft/tokens={tokens} " in logged[0]
    assert wg.shards[0].meta["batch_num_tokens"] == tokens


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_the_loss_is_the_mean_nll_of_the_label_tokens(path) -> None:
    from types import SimpleNamespace

    from label_sft.trainer import LabelSFTTrainer

    cfg = load_config(path)
    logp = -torch.rand(4, 9)
    mask = torch.zeros(4, 9)
    mask[:, 6:] = 1
    mask[1, 6] = 0
    padded = torch.cat([logp, torch.full((4, 1), 9.0)], dim=-1)
    tensors = {"rewards": torch.ones(4), "old_log_probs": padded, "response_mask": mask}
    batch = DataProto(tensors=tensors, meta={"batch_num_tokens": int(mask.sum())})
    trainer = SimpleNamespace()
    LabelSFTTrainer._label_advantages(trainer, batch)
    nll = -(logp * mask).sum() / 4
    assert trainer._label_metrics["label_sft/nll"] == pytest.approx(nll.item())
    batch.tensors["old_log_probs"] = (
        logp  # the engine cuts its own rows out of the padding
    )
    new = logp.clone().requires_grad_(True)
    batch.tensors["log_probs"] = new
    loss, _ = ALGORITHM_REGISTRY.get(cfg.algorithm.name)(cfg).compute_loss(batch)
    loss.backward()
    want = logp.clone().requires_grad_(True)
    (-(want * mask).sum() / mask.sum()).backward()
    assert torch.allclose(new.grad, want.grad)


def test_placeholder_rows_keep_their_place_and_never_train(make, tmp_path) -> None:
    lines = [json.loads(x) for x in SAMPLE.read_text().splitlines()]
    whole = make(CONFIGS[0])
    # A row withheld from a published file: no right label, a sentence for its prompt.
    lines[2] |= {"prompt": "This row was withheld.", "answer": []}
    source = tmp_path / "withheld.jsonl"
    source.write_text("".join(json.dumps(x) + "\n" for x in lines))
    t = make(CONFIGS[0], source)
    assert t._prompt_perm == whole._prompt_perm and len(t._dataset) == 6
    gone = [r for r in whole._label_rows if r not in t._label_rows]
    assert [r[2] for r in gone] == ["tool-shed"]
    assert t._label_rows == [r for r in whole._label_rows if r not in gone]


def test_a_prompt_over_the_limit_stops_the_run(make) -> None:
    with pytest.raises(ValueError, match=r"5 prompts are longer .*=20 tokens"):
        make(CONFIGS[0], SAMPLE, "policy.max_prompt_length=20")


@pytest.mark.parametrize(
    "override",
    [
        "val_steps=1",
        "checkpointing.resume=true",
        "policy.generation.vllm_cfg.temperature=0.8",
        "algorithm.loss_agg_mode=seq-mean-token-mean",
    ],
)
def test_settings_that_would_train_something_else_are_refused(make, override) -> None:
    with pytest.raises(ValueError, match="label SFT needs"):
        make(CONFIGS[0], SAMPLE, override)
