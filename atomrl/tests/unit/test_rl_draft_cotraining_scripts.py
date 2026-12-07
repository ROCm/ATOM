# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

EXAMPLE = Path(__file__).parents[2] / "examples" / "rl-draft-cotraining" / "scripts"
CONFIGS = EXAMPLE.parent / "configs"
RESULTS = EXAMPLE.parent / "results"


def _load(name: str):
    path = EXAMPLE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rl_draft_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_callback_scalars_keeps_every_numeric_key() -> None:
    summarize = _load("summarize")
    text = """
INFO callback step=1 timing/step_s=10 timing/gen_s=6 draft/loss=2.1e-2 note=x
INFO callback step=2 timing/step_s=8 rollout/spec_acceptance_length=3.5 val-core/acc/mean@1=0.5 nan=nan
"""

    rows = summarize.parse_callback_scalars(text)

    assert rows == [
        {
            "step": 1,
            "scalars": {
                "timing/step_s": 10.0,
                "timing/gen_s": 6.0,
                "draft/loss": 0.021,
            },
        },
        {
            "step": 2,
            "scalars": {
                "timing/step_s": 8.0,
                "rollout/spec_acceptance_length": 3.5,
                "val-core/acc/mean@1": 0.5,
            },
        },
    ]


def test_pair_math_uses_pooled_tokens_and_excludes_validation() -> None:
    summarize = _load("summarize")
    ar = [
        {
            "step": 1,
            "scalars": {
                "timing/step_s": 12.0,
                "timing/gen_s": 8.0,
                "timing_s/testing": 2.0,
                "perf/total_num_tokens": 100.0,
                "response_length/total": 80.0,
            },
        },
        {
            "step": 2,
            "scalars": {
                "timing/step_s": 18.0,
                "timing/gen_s": 12.0,
                "timing_s/testing": 0.0,
                "perf/total_num_tokens": 200.0,
                "response_length/total": 160.0,
            },
        },
    ]
    ds = [
        {
            "step": 1,
            "scalars": {
                "timing/step_s": 9.0,
                "timing/gen_s": 4.0,
                "timing_s/testing": 1.0,
                "perf/total_num_tokens": 90.0,
                "response_length/total": 72.0,
            },
        },
        {
            "step": 2,
            "scalars": {
                "timing/step_s": 11.0,
                "timing/gen_s": 6.0,
                "timing_s/testing": 0.0,
                "perf/total_num_tokens": 110.0,
                "response_length/total": 88.0,
            },
        },
    ]

    result = summarize.summarize_pair(ar, ds)

    assert result["all"]["wall_speedup"] == pytest.approx(1.5)
    assert result["all"]["pooled_e2e_ms_per_token"]["ar"] == pytest.approx(100.0)
    assert result["all"]["pooled_e2e_ms_per_token"]["dspark"] == pytest.approx(100.0)
    assert result["all"]["pooled_e2e_token_speedup"] == pytest.approx(1.0)
    assert result["all"]["pooled_rollout_token_speedup"] == pytest.approx(4 / 3)
    assert result["core_no_validation"]["wall_speedup"] == pytest.approx(28 / 19)


def test_acceptance_progression_and_scalar_series() -> None:
    summarize = _load("summarize")
    rows = [
        {
            "step": 1,
            "scalars": {
                "rollout/spec_acceptance_length": 3.4,
                "draft/loss": 0.02,
            },
        },
        {
            "step": 2,
            "scalars": {
                "rollout/spec_acceptance_length": 3.6,
                "draft/loss": 0.018,
            },
        },
    ]

    result = summarize.summarize_run(rows)

    assert result["acceptance"]["start"] == 3.4
    assert result["acceptance"]["end"] == 3.6
    assert result["acceptance"]["percent_change"] == pytest.approx(5.88235294)
    assert result["series"]["draft/loss"] == [
        {"step": 1, "value": 0.02},
        {"step": 2, "value": 0.018},
    ]


def _rows(*steps: int, validation_steps: tuple[int, ...] = ()):
    return [
        {
            "step": step,
            "scalars": {
                "timing/step_s": 1.0,
                **({"val-core/acc/mean@1": 0.5} if step in validation_steps else {}),
            },
        }
        for step in steps
    ]


@pytest.mark.parametrize(
    ("ar", "ds", "message"),
    [
        ([], [], "empty"),
        (_rows(1, 1), _rows(1, 2), "duplicate"),
        (_rows(1, 3), _rows(1, 3), "contiguous"),
        (_rows(1, 2), _rows(1, 2, 3), "step sets"),
    ],
)
def test_strict_pair_validation_rejects_invalid_steps(ar, ds, message: str) -> None:
    summarize = _load("summarize")

    with pytest.raises(ValueError, match=message):
        summarize.summarize_pair(ar, ds)


def test_expected_steps_requires_exact_one_through_n() -> None:
    summarize = _load("summarize")

    with pytest.raises(ValueError, match="expected exactly steps 1..10"):
        summarize.summarize_pair(
            _rows(*range(1, 7)), _rows(*range(1, 7)), expected_steps=10
        )


@pytest.mark.parametrize("missing_arm", ["ar", "dspark"])
def test_validation_steps_require_val_scalar_in_both_arms(missing_arm: str) -> None:
    summarize = _load("summarize")
    ar = _rows(*range(1, 11), validation_steps=(5, 10))
    ds = _rows(*range(1, 11), validation_steps=(5, 10))
    target = ar if missing_arm == "ar" else ds
    target[4]["scalars"].pop("val-core/acc/mean@1")

    with pytest.raises(ValueError, match=rf"{missing_arm}.*step 5.*val-"):
        summarize.summarize_pair(
            ar,
            ds,
            expected_steps=10,
            validation_steps={5, 10},
        )


@pytest.mark.parametrize(
    ("count", "validation_steps"),
    [(6, ()), (10, (5, 10))],
)
def test_valid_release6_and_paper10_pairs(
    count: int, validation_steps: tuple[int, ...]
) -> None:
    summarize = _load("summarize")
    ar = _rows(*range(1, count + 1), validation_steps=validation_steps)
    ds = _rows(*range(1, count + 1), validation_steps=validation_steps)

    result = summarize.summarize_pair(
        ar,
        ds,
        expected_steps=count,
        validation_steps=set(validation_steps),
    )

    assert result["ar"]["num_steps"] == count
    assert result["dspark"]["num_steps"] == count


def test_parse_validation_steps() -> None:
    summarize = _load("summarize")

    assert summarize.parse_step_list("5,10") == {5, 10}
    assert summarize.parse_step_list("") == set()
    with pytest.raises(ValueError, match="positive"):
        summarize.parse_step_list("0,5")


def test_markdown_includes_acceptance_aime_memory_and_kl() -> None:
    summarize = _load("summarize")
    ar = [
        {
            "step": 1,
            "scalars": {
                "timing/step_s": 2.0,
                "timing/gen_s": 1.0,
                "perf/total_num_tokens": 10.0,
                "throughput/gen_tok_per_s": 5.0,
                "val-core/acc/mean@1": 0.5,
                "mem/actor_max_reserved_gb": 100.0,
                "rollout_corr/kl": 0.001,
            },
        }
    ]
    ds = [
        {
            "step": 1,
            "scalars": {
                **ar[0]["scalars"],
                "rollout/spec_acceptance_length": 3.5,
            },
        }
    ]

    markdown = summarize.render_markdown(summarize.summarize_pair(ar, ds))

    assert "Acceptance" in markdown
    assert "AIME / validation" in markdown
    assert "Memory" in markdown
    assert "KL" in markdown


def test_upload_logs_every_scalar_and_adds_artifact(
    monkeypatch, tmp_path: Path
) -> None:
    upload = _load("upload_wandb")
    log = tmp_path / "trainer.log"
    config = tmp_path / "config.yaml"
    summary = tmp_path / "summary.json"
    log.write_text("step=1 loss=0.5 timing/step_s=7\n", encoding="utf-8")
    config.write_text("seed: 1\n", encoding="utf-8")
    summary.write_text(json.dumps({"speedup": 1.5}), encoding="utf-8")

    run = SimpleNamespace(
        log=Mock(),
        config=SimpleNamespace(update=Mock()),
        summary={},
        log_artifact=Mock(),
        finish=Mock(),
    )
    artifact = SimpleNamespace(add_file=Mock())
    wandb = SimpleNamespace(
        init=Mock(return_value=run), Artifact=Mock(return_value=artifact)
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    upload.upload(
        project="p",
        group="g",
        name="n",
        log_path=log,
        config_path=config,
        summary_path=summary,
        environment={"git_commit": "abc"},
    )

    run.log.assert_called_once_with(
        {"loss": 0.5, "timing/step_s": 7.0, "train/global_step": 1},
        step=1,
        commit=True,
    )
    assert artifact.add_file.call_args_list == [
        ((str(log),), {"name": "trainer.log"}),
        ((str(config),), {"name": "config.yaml"}),
        ((str(summary),), {"name": "summary.json"}),
    ]
    run.log_artifact.assert_called_once_with(artifact)
    assert run.summary["speedup"] == 1.5


def test_upload_uses_verified_training_metadata_and_run_id(
    monkeypatch, tmp_path: Path
) -> None:
    upload = _load("upload_wandb")
    log = tmp_path / "trainer.log"
    config = tmp_path / "config.yaml"
    summary = tmp_path / "summary.json"
    metadata = tmp_path / "metadata.json"
    log.write_text("step=1 timing/step_s=7\n", encoding="utf-8")
    config.write_text("seed: 1\n", encoding="utf-8")
    summary.write_text("{}\n", encoding="utf-8")
    metadata.write_text(
        json.dumps(
            {
                "git_commit": "training-commit",
                "log_sha256": upload._sha256(log),
                "config_sha256": upload._sha256(config),
            }
        ),
        encoding="utf-8",
    )
    run = SimpleNamespace(
        log=Mock(),
        config=SimpleNamespace(update=Mock()),
        summary={},
        log_artifact=Mock(),
        finish=Mock(),
    )
    artifact = SimpleNamespace(add_file=Mock())
    wandb = SimpleNamespace(
        init=Mock(return_value=run), Artifact=Mock(return_value=artifact)
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    upload.upload(
        project="p",
        group="g",
        name="n",
        log_path=log,
        config_path=config,
        summary_path=summary,
        metadata_path=metadata,
        run_id="existing",
    )

    assert wandb.init.call_args.kwargs["id"] == "existing"
    assert wandb.init.call_args.kwargs["resume"] == "allow"
    assert (
        wandb.init.call_args.kwargs["config"]["training_provenance"]["git_commit"]
        == "training-commit"
    )
    assert artifact.add_file.call_args_list[-1] == (
        (str(metadata),),
        {"name": "metadata.json"},
    )


def test_upload_refuses_metadata_hash_mismatch(tmp_path: Path) -> None:
    upload = _load("upload_wandb")
    log = tmp_path / "trainer.log"
    config = tmp_path / "config.yaml"
    summary = tmp_path / "summary.json"
    metadata = tmp_path / "metadata.json"
    log.write_text("step=1 timing/step_s=7\n", encoding="utf-8")
    config.write_text("seed: 1\n", encoding="utf-8")
    summary.write_text("{}\n", encoding="utf-8")
    metadata.write_text(
        json.dumps({"log_sha256": "0" * 64, "config_sha256": "1" * 64}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="log_sha256 mismatch"):
        upload.upload(
            project="p",
            group="g",
            name="n",
            log_path=log,
            config_path=config,
            summary_path=summary,
            metadata_path=metadata,
        )


def test_upload_without_metadata_marks_training_provenance_unknown(
    monkeypatch, tmp_path: Path
) -> None:
    upload = _load("upload_wandb")
    log = tmp_path / "trainer.log"
    config = tmp_path / "config.yaml"
    summary = tmp_path / "summary.json"
    log.write_text("step=1 timing/step_s=7\n", encoding="utf-8")
    config.write_text("seed: 1\n", encoding="utf-8")
    summary.write_text("{}\n", encoding="utf-8")
    run = SimpleNamespace(
        log=Mock(),
        config=SimpleNamespace(update=Mock()),
        summary={},
        log_artifact=Mock(),
        finish=Mock(),
    )
    wandb = SimpleNamespace(
        init=Mock(return_value=run),
        Artifact=Mock(return_value=SimpleNamespace(add_file=Mock())),
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    upload.upload(
        project="p",
        group="g",
        name="n",
        log_path=log,
        config_path=config,
        summary_path=summary,
    )

    config_payload = wandb.init.call_args.kwargs["config"]
    assert config_payload["training_provenance"] == "unknown"
    assert "upload_commit" in config_payload["upload_environment"]
    assert "git_commit" not in config_payload["upload_environment"]


def test_fixed_prompt_helpers_deduplicate_canonical_content() -> None:
    prepare = _load("prepare_data")
    rows = [
        {"prompt": [{"role": "user", "content": f"p{i}"}], "id": i} for i in range(32)
    ]
    rows.insert(
        1,
        {
            "prompt": [{"content": "p0", "role": "user"}],
            "id": "duplicate-with-different-key-order",
        },
    )

    selected = prepare.select_unique_prompt_indices(rows, count=32)

    assert len(selected) == 32
    assert selected[:2] == [0, 2]
    prepare.validate_unique_prompt_rows([rows[index] for index in selected], count=32)


def test_prepare_data_revisions_are_full_commits() -> None:
    prepare = _load("prepare_data")

    assert set(prepare.REVISIONS) == {"qwen", "dspark", "dapo_math", "aime"}
    assert all(
        len(revision) == 40
        and all(character in "0123456789abcdef" for character in revision)
        for revision in prepare.REVISIONS.values()
    )


def test_verified_results_are_not_ignored_but_run_outputs_are() -> None:
    repo = Path(__file__).parents[3]
    base = "atomrl/examples/rl-draft-cotraining/results"
    for name in ("verified_summary.md", "verified_summary.json", "provenance.json"):
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", f"{base}/{name}"],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1, result.stdout
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", f"{base}/runs/example/metadata.json"],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    assert ignored.returncode == 0


def test_provenance_has_full_hashes_and_positive_byte_counts() -> None:
    provenance = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))

    assert set(provenance["runs"]) == {
        "release_ar",
        "release_ds",
        "paper_ar",
        "paper_ds",
        "fixed_prompts32",
    }
    for run in provenance["runs"].values():
        assert len(run["log_sha256"]) == 64
        assert len(run["config_sha256"]) == 64
        assert run["log_bytes"] > 0
        assert len(run["wandb"]["run_id"]) == 8
        assert run["wandb"]["url"].endswith(run["wandb"]["run_id"])


def test_fixed_prompt_helpers_reject_too_few_or_preexisting_duplicates() -> None:
    prepare = _load("prepare_data")
    rows = [{"prompt": [{"role": "user", "content": f"p{i}"}]} for i in range(31)]

    with pytest.raises(ValueError, match="32 unique"):
        prepare.select_unique_prompt_indices(rows, count=32)
    with pytest.raises(ValueError, match="exactly 32 rows"):
        prepare.validate_unique_prompt_rows(rows, count=32)

    duplicate_rows = rows + [rows[0]]
    with pytest.raises(ValueError, match="32 unique"):
        prepare.validate_unique_prompt_rows(duplicate_rows, count=32)


def test_paper_configs_are_matched_except_for_dspark(monkeypatch) -> None:
    from atomrl.core.config import AtomRLConfig

    monkeypatch.setenv("DATA_ROOT", "/repro-data")
    ar_cfg = AtomRLConfig.from_yaml(CONFIGS / "paper_aligned_ar_bf16.yaml")
    ds_cfg = AtomRLConfig.from_yaml(CONFIGS / "paper_aligned_dspark_bf16.yaml")
    ar = asdict(ar_cfg)
    ds = asdict(ds_cfg)

    ar["policy"].pop("draft")
    ds["policy"].pop("draft")
    ar["policy"]["generation"]["atom_cfg"].pop("engine_kwargs")
    ds["policy"]["generation"]["atom_cfg"].pop("engine_kwargs")

    assert ar == ds
    assert ar_cfg.policy.model_name == "/repro-data/models/Qwen3-8B"
    assert ar_cfg.algorithm.name == "grpo"
    assert ar_cfg.policy.max_total_sequence_length == 20480
    assert ar_cfg.policy.max_response_length == 16384
    assert ar_cfg.policy.train_global_batch_size == 512
    assert ar_cfg.algorithm.grpo.num_generations == 16
    assert ar_cfg.controller.ray.actor.num_workers == 8
    assert ar_cfg.policy.generation.vllm_cfg.sleep_level == 2
    assert ar_cfg.val_steps == 5
    assert ar_cfg.val_batch_size == 0
    assert ds_cfg.policy.draft.learning_rate == pytest.approx(3e-5)
    assert ds_cfg.policy.draft.num_anchors == 64


def test_async_paper_configs_are_matched_except_for_dspark(monkeypatch) -> None:
    from atomrl.core.config import AtomRLConfig

    monkeypatch.setenv("DATA_ROOT", "/repro-data")
    monkeypatch.setenv("ATOMRL_WEIGHT_SYNC_DIR", "/dev/shm/joint-sync")
    ar_cfg = AtomRLConfig.from_yaml(
        CONFIGS / "paper_aligned_one_step_4plus4_ar_bf16.yaml"
    )
    ds_cfg = AtomRLConfig.from_yaml(
        CONFIGS / "paper_aligned_one_step_4plus4_dspark_bf16.yaml"
    )
    ar = asdict(ar_cfg)
    ds = asdict(ds_cfg)

    ar["policy"].pop("draft")
    ds["policy"].pop("draft")
    ar["policy"]["generation"]["atom_cfg"].pop("engine_kwargs")
    ds["policy"]["generation"]["atom_cfg"].pop("engine_kwargs")

    assert ar == ds
    assert ar_cfg.controller.ray.one_step_off_policy is True
    assert ar_cfg.controller.ray.actor.num_workers == 4
    assert ar_cfg.controller.ray.rollout.num_workers == 4
    assert ar_cfg.policy.generation.vllm_cfg.enable_sleep_mode is False
    assert ar_cfg.weight_sync.backend == "shared_folder"
    assert ar_cfg.num_training_steps == 100
    assert ar_cfg.val_steps == 5
    assert ds_cfg.policy.draft.learning_rate == pytest.approx(3e-5)
    assert ds_cfg.policy.draft.num_anchors == 64
