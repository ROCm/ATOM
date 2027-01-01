# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The configs against the RL configs they come from, the launcher and the examples' descriptions."""

import os
import re
import shutil
import subprocess

import pytest
from conftest import RECIPE

pytest.importorskip("omegaconf")
config = pytest.importorskip("atomrl.core.config")

DSV41RL = RECIPE.parent
FULL = "label_sft_dsv41_flash_fullparam_2node.yaml"
LORA = "label_sft_dsv41_flash_lora_1node.yaml"
BASE = {
    FULL: "grpo_dsv41_flash_fullparam_2node.yaml",
    LORA: "dapo_dsv41_flash_lora_routed_1node.yaml",
}
# What a run without a rollout sets otherwise, besides the batch, the lengths and the seeds.
CHANGED = {
    FULL: {
        "policy.adam_beta2",
        "policy.weight_decay",
        "policy.training.megatron_cfg.offload_params_during_rollout",
        "policy.training.megatron_cfg.release_grads_between_updates",
        "algorithm.grpo.num_generations",
        "algorithm.loss_agg_mode",
        "moe.r3.enabled",
    },
    LORA: {
        "policy.training.megatron_cfg.release_grads_between_updates",
        "policy.training.megatron_cfg.max_tokens_per_gpu",
        "policy.training.megatron_cfg.log_prob_max_tokens_per_gpu",
        "algorithm.dapo.num_generations",
    },
}
BATCH = {
    "policy.model_name",
    "policy.max_prompt_length",
    "policy.max_response_length",
    "policy.max_total_sequence_length",
    "policy.max_token_len_per_gpu",
    "policy.train_global_batch_size",
    "policy.gen_batch_size",
}
# DAPO's reward shaping and sampling: no reward is computed, every advantage is 1.
UNUSED = re.compile(
    r"algorithm\.dapo\.(overlong|filter_groups|max_resp_len|norm_adv_by_std)"
)


def flat(name: str) -> dict:
    from omegaconf import OmegaConf

    path = (RECIPE if name in BASE else DSV41RL) / "configs" / name
    cfg = OmegaConf.to_container(OmegaConf.structured(config.load_config(path)))
    out = {}

    def walk(key, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{key}.{k}", v)
        elif not key.startswith("policy.generation."):
            out[key] = value

    for part in ("cluster", "controller", "policy", "algorithm", "moe", "quantization"):
        walk(part, cfg[part])
    return out


@pytest.fixture(autouse=True)
def data_root(monkeypatch):
    monkeypatch.setenv("DATA_ROOT", "/data")


@pytest.mark.parametrize("name", [FULL, LORA])
def test_a_config_trains_as_the_rl_config_it_comes_from(name) -> None:
    mine, base = flat(name), flat(BASE[name])
    differs = {k for k in mine.keys() | base.keys() if mine.get(k) != base.get(k)}
    differs = {k for k in differs if not UNUSED.match(k)}
    assert differs - BATCH == CHANGED[name]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")
@pytest.mark.parametrize(
    ("name", "model", "seed"),
    [
        (FULL, "DeepSeek-V4.1-Flash-bf16experts", 20086),
        (LORA, "DeepSeek-V4.1-Flash", 10086),
    ],
)
def test_the_launcher_hands_over_the_run(tmp_path, name, model, seed) -> None:
    ex = tmp_path / "DSv41RL"
    shutil.copytree(
        RECIPE, ex / RECIPE.name, ignore=shutil.ignore_patterns("__pycache__")
    )
    (ex / "run_dsv41.sh").write_text("env\n")
    env = {
        "PATH": os.environ["PATH"],
        "DATA_ROOT": str(tmp_path),
        "RL_ROOT": "/opt/atomrl",
        "TRAIN_FILE": "/t.parquet",
        "CONFIG": f"examples/DSv41RL/{RECIPE.name}/configs/{name}",
        "LOG": f"{tmp_path}/logs/one.log",
        "PREFLIGHT": "0",
        "PYTHONPATH": "/mine",
        "EXTRA_OVERRIDE": "policy.learning_rate=1",
    }
    script = str(ex / RECIPE.name / "train" / "run_train.sh")
    r = subprocess.run(
        ["bash", script], env=env, capture_output=True, text=True, check=True
    )
    got = dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)
    assert got["CONFIG"] == str(ex / RECIPE.name / "configs" / name)
    assert got["MODEL_PATH"] == f"{tmp_path}/models/{model}"
    assert got["STEPS"] == "88" and got["LABEL_SFT"] == "1" and got["VAL_FILE"] == ""
    assert got["EXTRA_OVERRIDE"].split() == [
        f"seed={seed}",
        f"reward.shuffle_seed={seed}",
        "policy.learning_rate=1",
    ]
    train = ex / RECIPE.name / "train"
    assert got["PYTHONPATH"] == f"{train}/hook:{train}:/mine"
    where = "optstate/trained-one" if name == FULL else "fde_triage/one"
    assert got["LABEL_SFT_SAVE_DIR"] == f"{tmp_path}/{where}"


def test_the_examples_name_this_directorys_files() -> None:
    harness = pytest.importorskip("examples.harness.manifest")
    mine = [e for e in harness.load().examples if e.source.parent == RECIPE]
    assert {e.nodes for e in mine} == {1, 2}
    for e in mine:
        assert e.smoke.env["SAVE_DIR"] == "" and "SAVE_DIR" not in e.full.env
        assert e.full.steps == 88 and e.full.config == e.smoke.config
