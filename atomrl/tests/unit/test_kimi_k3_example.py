# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Kimi K3 DSpark example: configs, launch overrides and helper scripts.

The example runs on five GPU nodes, so nothing here starts it. These tests pin
what can be checked without a GPU: that the configs load into the trainer's
schema and keep the settings a silent failure hides behind, that the overrides
the launch scripts pass name real config fields, and that the pure parts of the
helper scripts compute what the trainer computes.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from atomrl.core.config import AtomRLConfig
from atomrl.engine.inference.atom_teacher_engine import (
    _reject_unknown_engine_settings,
    _require_single_step_prefill,
)
from atomrl.models import DSparkModel
from atomrl.models.dspark_hf_import import load_dspark_from_hf
from atomrl.trainer.spec_distill_trainer import SpecDistillTrainer
from examples.harness.manifest import ATOMRL_DIR, EXAMPLES_DIR, manifest_paths
from safetensors.torch import load_file, save_file

EXAMPLE = EXAMPLES_DIR / "SDDD" / "Kimi_K3_SDDD_MI350_ATOM"
TRAIN_CONFIG = EXAMPLE / "configs" / "train_from_scratch.yaml"
SMOKE_CONFIG = EXAMPLE / "configs" / "smoke_test.yaml"
REPO_ROOT = ATOMRL_DIR.parent

_TEXT_SUFFIXES = {".md", ".py", ".sh", ".yaml"}
_HEADER_LINE = "SPDX-License-Identifier: MIT"


def _example_files() -> list[Path]:
    return sorted(
        path
        for path in EXAMPLE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


def _text_files() -> list[Path]:
    return [
        path
        for path in _example_files()
        if path.suffix in _TEXT_SUFFIXES or path.name == "Dockerfile"
    ]


def _load_script(relative: str):
    path = EXAMPLE / relative
    spec = importlib.util.spec_from_file_location("k3_example_" + path.stem, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atom_config_fields() -> set[str]:
    """Field names of ``atom.config.Config``, read without importing ATOM."""
    tree = ast.parse((REPO_ROOT / "atom" / "config.py").read_text(encoding="utf-8"))
    config = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Config"
    )
    return {
        node.target.id
        for node in config.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }


@pytest.fixture
def site_env(monkeypatch):
    """The environment variables the configs take their paths from."""
    monkeypatch.setenv("MODEL_PATH", "/models/Kimi-K3")
    monkeypatch.setenv("DATASET_PATH", "/data/train.jsonl")
    monkeypatch.setenv("EVAL_FIXED_PATH", "/data/eval_fixed_128.pt")


# -------------------------------------------------------------------- configs
@pytest.mark.parametrize("path", [TRAIN_CONFIG, SMOKE_CONFIG], ids=lambda p: p.name)
def test_k3_configs_load_into_trainer_config(path: Path, site_env) -> None:
    config = AtomRLConfig.from_yaml(path)

    spec = config.algorithm.spec_distill
    assert spec.draft_type == "dspark"
    assert spec.sequential_mode == "streaming_disaggregated"
    assert spec.teacher_replicas == 4
    assert spec.stream_prefetch_batches >= spec.teacher_replicas
    assert len(spec.aux_hidden_state_layer_ids) == spec.num_target_layers == 5
    assert config.algorithm.teacher.inference_backend == "atom"
    assert config.algorithm.teacher.model_name == "/models/Kimi-K3"
    assert config.policy.model_name == "/models/Kimi-K3"
    assert config.policy.train_global_batch_size == 128
    assert config.policy.learning_rate == 5e-5
    assert config.policy.min_lr == 2e-6
    assert config.policy.lr_decay_style == "cosine"
    assert config.mooncake.protocol == "tcp"
    assert config.mooncake.enable_gpu_direct is False
    assert config.mooncake.enable_hard_pin is True
    assert config.dataset.chat_template == "kimi-k3"
    assert config.dataset.last_turn_loss_only == "true"
    assert config.dataset.min_loss_tokens == 14
    assert config.dataset.drop_overlong is True
    assert config.dataset.thinking is True
    assert config.reward.dataset == "/data/train.jsonl"
    assert config.quantization.training.lumen_linear is True

    # ATOM drops settings it does not know and captures the wrong hidden
    # states under some it does. Neither raises in ATOM, so the teacher actor
    # runs these same two checks at start.
    atom_settings = dict(config.algorithm.teacher.atom)
    window = config.policy.max_total_sequence_length
    _reject_unknown_engine_settings(atom_settings, _atom_config_fields())
    _require_single_step_prefill(atom_settings, window)
    assert atom_settings["max_model_len"] == window
    assert atom_settings["max_num_batched_tokens"] >= atom_settings["max_model_len"]
    assert atom_settings["kv_cache_dtype"] == "fp8"

    # The eval rows split evenly over the draft ranks.
    group = config.cluster.gpus_per_node * config.eval.micro_batch_size
    assert config.eval.enabled
    assert config.eval.num_samples % group == 0


def test_k3_training_run_is_three_epochs_with_a_fixed_eval_slice(site_env) -> None:
    config = AtomRLConfig.from_yaml(TRAIN_CONFIG)

    assert config.num_training_steps == 57849
    assert config.policy.max_total_sequence_length == 32768
    assert config.eval.interval == 1500
    assert config.eval.extra_slices == [
        {"path": "/data/eval_fixed_128.pt", "prefix": "eval_fixed"}
    ]
    assert config.checkpointing.save_total_limit == 10
    assert config.checkpointing.checkpoint_dir.endswith("kimi_k3_dspark_atom")


def test_k3_configs_use_no_unknown_fields(tmp_path, site_env) -> None:
    """A setting the trainer does not read is refused, not carried silently."""
    text = TRAIN_CONFIG.read_text(encoding="utf-8")
    anchor = "    draft_type: dspark\n"
    assert anchor in text
    stale = tmp_path / "stale.yaml"
    stale.write_text(
        text.replace(anchor, anchor + "    grad_accum_steps: 1\n"), encoding="utf-8"
    )

    with pytest.raises(Exception, match="grad_accum_steps"):
        AtomRLConfig.from_yaml(stale)


def _flatten(node, prefix: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        flat: dict[str, object] = {}
        for key, value in node.items():
            flat.update(_flatten(value, f"{prefix}{key}."))
        return flat
    return {prefix[:-1]: node}


def test_smoke_config_differs_from_training_only_in_run_length() -> None:
    """The smoke run must warm the token cache and the engine the real run uses."""
    train = _flatten(yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf-8")))
    smoke = _flatten(yaml.safe_load(SMOKE_CONFIG.read_text(encoding="utf-8")))

    differing = {
        key for key in train.keys() | smoke.keys() if train.get(key) != smoke.get(key)
    }
    assert differing == {
        "num_training_steps",
        "algorithm.spec_distill.stream_prefetch_batches",
        "eval.interval",
        "eval.num_samples",
        "eval.extra_slices",
        "checkpointing.checkpoint_dir",
        "checkpointing.save_steps",
        "checkpointing.save_total_limit",
    }
    assert smoke["num_training_steps"] == 5


# ------------------------------------------------------------- launch scripts
def _rank_script_overrides() -> list[str]:
    text = (EXAMPLE / "run_multinode_rank.sh").read_text(encoding="utf-8")
    block = re.search(r"OVERRIDES=\(\n(.*?)\n\s*\)", text, re.DOTALL).group(1)
    overrides = [line.strip().strip('"') for line in block.splitlines()]
    return [re.sub(r"\$\{[^}]+\}", "/site/path", item) for item in overrides]


def test_launch_overrides_name_real_config_fields(site_env) -> None:
    launcher = _load_script("ray_multinode_launcher.py")
    rank_overrides = _rank_script_overrides()
    assert "controller.ray.enabled=false" in rank_overrides

    overrides = launcher._runtime_overrides(
        rank_overrides,
        gpus_per_node=8,
        teacher_replicas=3,
        actor_prefix="k3-teacher",
        weights_path="/shared/cache/teacher-static-weights.pt",
        master_addr="192.0.2.1:51000",
        metadata_server="http://192.0.2.1:8100/metadata",
        protocol="tcp",
        devices="",
        global_segment_size="256GB",
        local_buffer_size="8GB",
        lease_ttl_s=3600.0,
    )
    config = AtomRLConfig.from_yaml(TRAIN_CONFIG, overrides=overrides)

    spec = config.algorithm.spec_distill
    assert spec.sequential_mode == "streaming_disaggregated"
    assert spec.teacher_replicas == 3
    assert spec.teacher_actor_prefix == "k3-teacher"
    assert spec.teacher_weights_path == "/shared/cache/teacher-static-weights.pt"
    assert config.mooncake.master_server_address == "192.0.2.1:51000"
    assert config.mooncake.kv_lease_ttl_s == 3600.0
    assert config.mooncake.device_name == ""
    assert config.cluster.num_nodes == 1
    assert config.checkpointing.checkpoint_dir == "/site/path"
    # An empty value after the equals sign parses as None, which the str field
    # refuses, so the device list is passed only when there is one.
    assert not any(item.startswith("mooncake.device_name=") for item in overrides)


def test_launcher_passes_rdma_devices_when_given() -> None:
    launcher = _load_script("ray_multinode_launcher.py")

    overrides = launcher._runtime_overrides(
        [],
        gpus_per_node=8,
        teacher_replicas=4,
        actor_prefix="k3-teacher",
        weights_path="/w.pt",
        master_addr="192.0.2.1:51000",
        metadata_server="http://192.0.2.1:8100/metadata",
        protocol="rdma",
        devices="hca_0,hca_1",
        global_segment_size="256GB",
        local_buffer_size="8GB",
        lease_ttl_s=3600.0,
    )

    assert "mooncake.device_name=hca_0,hca_1" in overrides
    assert "mooncake.protocol=rdma" in overrides


def test_launcher_puts_the_draft_on_the_requested_node() -> None:
    launcher = _load_script("ray_multinode_launcher.py")
    nodes = [{"NodeManagerAddress": f"192.0.2.{i}"} for i in range(1, 6)]

    teachers, draft = launcher._partition_nodes(nodes, "192.0.2.3")

    assert draft is nodes[2]
    assert teachers == [nodes[0], nodes[1], nodes[3], nodes[4]]
    with pytest.raises(RuntimeError, match=r"192\.0\.2\.9"):
        launcher._partition_nodes(nodes, "192.0.2.9")


# -------------------------------------------------------------------- helpers
def _rows(lengths: list[int]) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    return [
        {
            "input_ids": rng.integers(1, 50, size=n).astype(np.int32),
            "loss_mask": (rng.random(n) > 0.5).astype(np.uint8),
        }
        for n in lengths
    ]


def test_reported_step_count_stops_before_the_eval_tail() -> None:
    preprocess = _load_script("selfcheck/preprocess_dataset.py")

    # The released training set: 2,468,457 rows survive preprocessing, and the
    # shipped run is three epochs of it.
    epoch = preprocess.training_steps(2_468_457, eval_samples=128, batch_size=128)
    config = yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf-8"))
    assert 3 * epoch == config["num_training_steps"]
    # The last batch a step may draw ends before the first eval row.
    steps = preprocess.training_steps(1000, eval_samples=128, batch_size=128)
    assert steps * 128 <= 1000 - 128 < (steps + 1) * 128


def test_fixed_eval_slice_holds_the_rows_the_trainer_evaluates() -> None:
    build_eval_slice = _load_script("selfcheck/build_eval_slice.py")
    data = _rows([5, 9, 12, 7, 20, 3])
    window = 12

    rows = build_eval_slice.eval_rows(data, num_samples=4, max_length=window)

    trainer = SpecDistillTrainer.__new__(SpecDistillTrainer)
    trainer._preprocessed = data
    trainer._rank = 0
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(max_total_sequence_length=window)
    )
    trainer._build_eval_cache(num_samples=4)
    assert len(rows) == len(trainer._eval_cache) == 4
    for row, (ids, _, loss_mask) in zip(rows, trainer._eval_cache, strict=True):
        assert torch.equal(row["input_ids"], ids[0])
        assert torch.equal(row["loss_mask"], loss_mask[0])
    # The longest row is cut to the window, as the trainer cuts it.
    assert max(len(row["input_ids"]) for row in rows) == window - 1


def test_preflight_accepts_the_shipped_configs_and_refuses_a_truncating_one(
    tmp_path,
) -> None:
    preflight = _load_script("selfcheck/preflight.py")
    known = _atom_config_fields()

    preflight.check_config(TRAIN_CONFIG, known)
    preflight.check_config(SMOKE_CONFIG, known)
    assert preflight.FAILURES == []

    # ATOM enables prefix caching unless told otherwise, so leaving the key out
    # is as bad as setting it true.
    text = TRAIN_CONFIG.read_text(encoding="utf-8")
    assert "      enable_prefix_caching: false\n" in text
    broken = tmp_path / "broken.yaml"
    broken.write_text(
        text.replace("      enable_prefix_caching: false\n", ""), encoding="utf-8"
    )
    preflight.check_config(broken, known)
    assert any("single scheduler step" in label for label in preflight.FAILURES)


# --------------------------------------------------------------------- export
def _five_layer_draft() -> DSparkModel:
    return DSparkModel(
        hidden_dim=32,
        vocab_size=64,
        num_heads=4,
        num_kv_heads=4,
        num_layers=5,
        num_target_layers=5,
        block_size=3,
        ffn_dim=64,
        anchor_num=4,
        markov_rank=8,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        mask_token_id=63,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
    )


def _write_training_run(tmp_path: Path, draft: DSparkModel) -> tuple[Path, Path]:
    """A trainer checkpoint and a teacher directory holding the embedding."""
    checkpoint = tmp_path / "checkpoint_500.pt"
    torch.save(
        {"step": 500, "state_dict": {"model_state_dict": draft.state_dict()}},
        checkpoint,
    )
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    embedding_key = "language_model.model.embed_tokens.weight"
    save_file(
        {embedding_key: torch.randn(64, 32)},
        str(teacher / "model-00001-of-00001.safetensors"),
    )
    (teacher / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {embedding_key: "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    return checkpoint, teacher


def test_exported_draft_loads_back_into_the_training_model(tmp_path) -> None:
    export = _load_script("scripts/export_dspark_hf.py")
    torch.manual_seed(0)
    source = _five_layer_draft()
    checkpoint, teacher = _write_training_run(tmp_path, source)
    output = tmp_path / "draft"

    export.main(
        [
            "--ckpt",
            str(checkpoint),
            "--base-model",
            str(teacher),
            "--output",
            str(output),
            # The tiny draft's sizes are not Kimi K3's.
            "--skip-config-check",
        ]
    )

    exported: dict[str, torch.Tensor] = {}
    for shard in sorted(output.glob("*.safetensors")):
        exported.update(load_file(str(shard)))
    assert set(exported) == export._expected_atom_keys()
    assert {tensor.dtype for tensor in exported.values()} == {torch.bfloat16}
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(exported)

    torch.manual_seed(1)
    target = _five_layer_draft()
    load_dspark_from_hf(target, str(output))
    for name, param in source.named_parameters():
        restored = dict(target.named_parameters())[name]
        assert torch.equal(restored.to(torch.bfloat16), param.to(torch.bfloat16)), name


def test_export_refuses_a_checkpoint_missing_a_tensor_atom_reads(tmp_path) -> None:
    export = _load_script("scripts/export_dspark_hf.py")
    draft = _five_layer_draft()
    state = draft.state_dict()
    del state["hidden_norm.weight"]
    checkpoint, teacher = _write_training_run(tmp_path, draft)
    torch.save({"step": 1, "state_dict": {"model_state_dict": state}}, checkpoint)

    with pytest.raises(SystemExit, match=r"context_norm\.weight"):
        export.main(
            [
                "--ckpt",
                str(checkpoint),
                "--base-model",
                str(teacher),
                "--output",
                str(tmp_path / "draft"),
                "--skip-config-check",
            ]
        )


def test_exported_config_matches_the_training_config(tmp_path) -> None:
    export = _load_script("scripts/export_dspark_hf.py")
    config = export._export_config()
    trained = export._draft_cfg_from_yaml(str(TRAIN_CONFIG))

    assert export._check_against_training_config(config, trained) == []
    # Absent, as in the published Kimi-K3-DSpark config.
    assert "rope_interleave" not in config

    trained["draft"]["markov_rank"] = 128
    trained["spec_distill"]["aux_hidden_state_layer_ids"] = [2, 23, 47, 71, 88]
    problems = export._check_against_training_config(config, trained)
    assert len(problems) == 2
    assert any("markov_rank" in line for line in problems)
    assert any("target_layer_ids" in line for line in problems)

    # A field the YAML leaves out was trained at the trainer's default.
    text = TRAIN_CONFIG.read_text(encoding="utf-8")
    line = "    rms_norm_eps: 1.0e-5\n"
    assert line in text
    partial = tmp_path / "partial.yaml"
    partial.write_text(text.replace(line, ""), encoding="utf-8")
    (problem,) = export._check_against_training_config(
        config, export._draft_cfg_from_yaml(str(partial))
    )
    assert "rms_norm_eps" in problem


def _atom_dspark_rope_is_neox(config: dict) -> bool:
    """``is_neox_style`` ATOM's K3 DSpark draft resolves from ``config``.

    Read from ATOM's source rather than restated, so a change in how ATOM
    parses ``rope_interleave`` fails here instead of in the served draft.
    """
    utils_path = REPO_ROOT / "atom" / "models" / "utils.py"
    resolver = next(
        node
        for node in ast.parse(utils_path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "is_neox_rope_style"
    )
    namespace = {"PretrainedConfig": object}
    code = compile(
        ast.Module(body=[resolver], type_ignores=[]), str(utils_path), "exec"
    )
    # The checked-in resolver, without importing ATOM's GPU stack.
    exec(code, namespace)  # noqa: S102

    model_path = REPO_ROOT / "atom" / "models" / "kimi_k3_dspark.py"
    calls = [
        node
        for node in ast.walk(ast.parse(model_path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "is_neox_rope_style"
    ]
    assert len(calls) == 1, f"{model_path.name} resolves its rope {len(calls)} times"
    attr = ast.literal_eval(calls[0].args[1])
    keywords = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}

    return namespace["is_neox_rope_style"](SimpleNamespace(**config), attr, **keywords)


def test_atom_serves_the_exported_config_with_the_trained_rotation() -> None:
    export = _load_script("scripts/export_dspark_hf.py")
    config = export._export_config()
    trained = export._draft_cfg_from_yaml(str(TRAIN_CONFIG))

    # DSparkModel rotates interleaved pairs, i.e. is_neox_style=False.
    assert _atom_dspark_rope_is_neox(config) is False
    assert _atom_dspark_rope_is_neox({**config, "rope_interleave": True}) is False
    assert _atom_dspark_rope_is_neox({**config, "rope_interleave": False}) is True

    interleaved = {**config, "rope_interleave": True}
    assert export._check_against_training_config(interleaved, trained) == []
    half_split = {**config, "rope_interleave": False}
    problems = export._check_against_training_config(half_split, trained)
    assert len(problems) == 1
    assert "rope_interleave" in problems[0]


# ---------------------------------------------------------------- repository
def test_k3_example_files_are_licensed_and_free_of_internal_paths_and_cjk() -> None:
    internal = re.compile(
        r"jimguo|bzhuo|danyzhan|m2m_nobackup|crs-m2m|/home/|shared_nfs|spur"
        r"|lumenrl|LUMENRL|Lumen-RL"
    )
    cjk = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")
    files = _text_files()
    assert len(files) >= 14

    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not internal.search(text), (path.name, internal.search(text).group(0))
        assert not cjk.search(text), path.name
        if path.suffix != ".md":
            head = text.splitlines()[:4]
            assert any(_HEADER_LINE in line for line in head), path.name


def test_k3_example_scripts_parse() -> None:
    python_files = [p for p in _example_files() if p.suffix == ".py"]
    shell_files = [p for p in _example_files() if p.suffix == ".sh"]
    assert len(python_files) >= 6 and len(shell_files) >= 5

    for path in python_files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    for path in shell_files:
        result = subprocess.run(
            [bash, "-n", str(path)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, (path.name, result.stderr)


def test_every_environment_knob_the_example_names_is_read_somewhere() -> None:
    """The README and the scripts must not document a variable nothing reads."""
    name = re.compile(r"ATOMRL_[A-Z0-9_]+")
    package = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ATOMRL_DIR / "atomrl").rglob("*.py")
        if "lumen" not in path.relative_to(ATOMRL_DIR).parts
    )
    read = set(name.findall(package))
    for path in _example_files():
        text = path.read_text(encoding="utf-8") if path in _text_files() else ""
        if path.suffix == ".py":
            read |= set(re.findall(r"""["'](ATOMRL_[A-Z0-9_]+)["']""", text))
        if path.suffix == ".sh":
            read |= set(re.findall(r"\$\{?(ATOMRL_[A-Z0-9_]+)", text))

    for path in _text_files():
        named = set(name.findall(path.read_text(encoding="utf-8")))
        assert named <= read, (path.name, sorted(named - read))


_SETTING = r"(?<![A-Z0-9_])(?:NCCL|MOONCAKE|ATOMRL)_[A-Z0-9_]+"
# What the rank script works out itself and hands to the container.
_SET_BY_THE_RANK_SCRIPT = {
    "ATOMRL_CONFIG",
    "ATOMRL_DRAFT_NODE_IP",
    "ATOMRL_GPUS_PER_NODE",
    "ATOMRL_LOG_DIR",
    "ATOMRL_NUM_NODES",
    "ATOMRL_OVERRIDES",
    "ATOMRL_REPO_ROOT",
    "ATOMRL_SHARED_CACHE_DIR",
    "NCCL_TIMEOUT",
}


def test_settings_exported_before_launch_reach_the_nodes() -> None:
    """The launch script starts each rank with a fixed list of variables."""
    rank = (EXAMPLE / "run_multinode_rank.sh").read_text(encoding="utf-8")
    launch = (EXAMPLE / "scripts" / "launch_multinode.sh").read_text(encoding="utf-8")
    code = "\n".join(
        line for line in rank.splitlines() if not line.lstrip().startswith("#")
    )
    read_on_the_node = set(re.findall(_SETTING, code)) - _SET_BY_THE_RANK_SCRIPT
    assert len(read_on_the_node) >= 15

    forwarded = set(re.findall(_SETTING, launch))
    assert read_on_the_node <= forwarded, sorted(read_on_the_node - forwarded)


def test_launcher_settings_reach_the_container() -> None:
    launcher = (EXAMPLE / "ray_multinode_launcher.py").read_text(encoding="utf-8")
    rank = (EXAMPLE / "run_multinode_rank.sh").read_text(encoding="utf-8")
    read_by_the_launcher = set(re.findall(rf"""["']({_SETTING})["']""", launcher))
    assert len(read_by_the_launcher) >= 14

    code = "\n".join(
        line for line in rank.splitlines() if not line.lstrip().startswith("#")
    )
    passed = set(re.findall(_SETTING, code))
    assert read_by_the_launcher <= passed, sorted(read_by_the_launcher - passed)


_RECORDING_RANK_SCRIPT = """#!/usr/bin/env bash
# Stands in for run_multinode_rank.sh: records the environment it starts with.
env > "$LOG_DIR/env-rank-$SLURM_PROCID.txt"
coord="$SHARED_ROOT/coord/kimi_k3_dspark_atom_$ATOMRL_RUN_ID"
mkdir -p "$coord"
if [[ "$SLURM_PROCID" == 0 ]]; then echo "$SLURM_NTASKS" > "$coord/cluster-ready"; fi
"""
# `onnode` as ssh would behave: the command arrives as one string, and nothing
# of the launching shell's environment comes with it.
_ONNODE = """
onnode() { env -i PATH="$PATH" HOME="$HOME" bash -c "$2"; }
sleep() { command sleep 0.2; }
"""


def test_launch_script_starts_each_rank_with_the_settings_exported_to_it(
    tmp_path,
) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    example = tmp_path / "example"
    example.mkdir()
    (example / "run_multinode_rank.sh").write_text(_RECORDING_RANK_SCRIPT)
    (tmp_path / "onnode.env").write_text(_ONNODE)
    exported = {
        "NCCL_SOCKET_IFNAME": "eth0",
        "NCCL_IB_HCA": "=mlx5_0:1,mlx5_1:1",
        "MOONCAKE_PROTOCOL": "rdma",
        "MOONCAKE_DEVICE_NAME": "mlx5_0,mlx5_1",
        "MOONCAKE_KV_LEASE_TTL_S": "7200",
        "ATOMRL_DISAGG_PREFETCH": "0",
        "ATOMRL_TEACHER_ACTOR_PREFIX": "it's $HOME; `id`",
    }
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "ONNODE_ENV": str(tmp_path / "onnode.env"),
        "K3_NODES": "n0 n1",
        "EXAMPLE_DIR": str(example),
        "RUN_ID": "probe",
        "DATA_ROOT": str(tmp_path / "data"),
        "SHARED_ROOT": str(tmp_path / "shared"),
        "MODEL": str(tmp_path / "data" / "model"),
        "DATASET_PATH": str(tmp_path / "data" / "train.jsonl"),
        "TOKEN_CACHE_DIR": str(tmp_path / "data" / "cache"),
        "CKPT_DIR": str(tmp_path / "shared" / "ckpt"),
        # Set but empty: left to the rank script's default.
        "MOONCAKE_GLOBAL_SEGMENT_SIZE": "",
        **exported,
    }

    result = subprocess.run(
        [bash, str(EXAMPLE / "scripts" / "launch_multinode.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    logs = tmp_path / "shared" / "logs" / "kimi_k3_dspark_atom_probe"
    for rank in (0, 1):
        started_with = dict(
            line.split("=", 1)
            for line in (logs / f"env-rank-{rank}.txt").read_text().splitlines()
            if "=" in line
        )
        for name, value in exported.items():
            assert started_with.get(name) == value, (rank, name)
        assert "MOONCAKE_GLOBAL_SEGMENT_SIZE" not in started_with
        assert "ATOMRL_TORCH_MASTER_PORT" not in started_with
        assert started_with["SLURM_PROCID"] == str(rank)


_FAKE_DOCKER = """#!/usr/bin/env bash
# Stands in for docker: one image id, a Ray cluster of two live nodes, and a
# record of the command line the launcher is started with.
case "$1" in
    image) echo sha256:probe ;;
    exec)
        if [[ "${!#}" == *ray_multinode_launcher.py ]]; then
            printf '%s\\n' "$@" >"$DOCKER_RECORD"
        else
            echo 2
        fi ;;
esac
"""
_FAKE_HOSTNAME = """#!/usr/bin/env bash
if [[ "${1:-}" == -I ]]; then echo 192.0.2.1; else echo n0; fi
"""


@pytest.mark.parametrize(
    ("config_name", "suffix"),
    [("train_from_scratch.yaml", ""), ("smoke_test.yaml", "_smoke")],
)
def test_smoke_run_checkpoints_beside_the_training_run(
    tmp_path, config_name, suffix
) -> None:
    """Its save_total_limit of 1 would empty the training run's directory."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", _FAKE_DOCKER), ("hostname", _FAKE_HOSTNAME)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    shared = tmp_path / "shared"
    coord = shared / "coord" / "kimi_k3_dspark_atom_probe"
    coord.mkdir(parents=True)
    # The other rank, already started from the same image.
    (coord / "node-1").write_text("n1 192.0.2.2\n")
    (coord / "image-1").write_text("sha256:probe\n")
    (coord / "ray-1").touch()
    present = tmp_path / "present"
    present.touch()
    record = tmp_path / "launcher-args.txt"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "SLURM_PROCID": "0",
        "SLURM_NTASKS": "2",
        "ATOMRL_RUN_ID": "probe",
        "DATA_ROOT": str(tmp_path / "data"),
        "SHARED_ROOT": str(shared),
        "MODEL_PATH": str(present),
        "DATASET_PATH": str(present),
        "EVAL_FIXED_PATH": str(present),
        "CKPT_DIR": str(shared / "ckpt"),
        "CONFIG_NAME": config_name,
        "DOCKER_RECORD": str(record),
    }

    result = subprocess.run(
        [bash, str(EXAMPLE / "run_multinode_rank.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    checkpoint_dir = f"{shared / 'ckpt'}{suffix}"
    (overrides,) = [
        line
        for line in record.read_text().splitlines()
        if line.startswith("ATOMRL_OVERRIDES=")
    ]
    assert f"checkpointing.checkpoint_dir={checkpoint_dir} " in overrides
    assert Path(checkpoint_dir).is_dir()


def test_preflight_refuses_an_environment_that_switches_compilation_off(
    monkeypatch,
) -> None:
    """The base image is not ours to read; the image build runs this instead."""
    preflight = _load_script("selfcheck/preflight.py")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    preflight.check_environment()
    assert preflight.FAILURES == []

    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    preflight.check_environment()
    assert any("torch.compile" in label for label in preflight.FAILURES)
    assert "check_environment()" in inspect.getsource(preflight.main)


def test_k3_image_and_scripts_do_not_switch_torch_compile_off() -> None:
    """The draft's attention is only fast compiled; AtomRL's own images turn it off."""
    switched_off = re.compile(r"(TORCHDYNAMO_DISABLE|TORCH_COMPILE_DISABLE)=[\"']?1")
    for relative in ("docker/Dockerfile", "run_multinode_rank.sh"):
        text = (EXAMPLE / relative).read_text(encoding="utf-8")
        assert switched_off.search(text) is None, relative
    # What the base image sets is checked when the image is built.
    dockerfile = (EXAMPLE / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "selfcheck/preflight.py" in dockerfile


def test_docs_export_the_checkpoint_the_run_ends_on() -> None:
    readme = (EXAMPLE / "README.md").read_text(encoding="utf-8")
    exporter = (EXAMPLE / "scripts" / "export_dspark_hf.py").read_text(encoding="utf-8")
    last_step = yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf-8"))[
        "num_training_steps"
    ]
    for text in (readme, exporter):
        assert set(re.findall(r"checkpoint_(\d+)\.pt", text)) == {str(last_step)}


def test_readme_names_only_files_that_exist() -> None:
    readme = (EXAMPLE / "README.md").read_text(encoding="utf-8")
    referenced = set(
        re.findall(
            r"(?<![\w/.-])((?:configs|docker|scripts|selfcheck|benchmark)/[\w./-]*\w)",
            readme,
        )
    )
    assert len(referenced) >= 10

    for relative in sorted(referenced):
        assert (EXAMPLE / relative).exists(), relative
    assert "CPU" in readme and "Silent failure modes" in readme
    family = (EXAMPLES_DIR / "SDDD" / "README.md").read_text(encoding="utf-8")
    assert "Kimi_K3_SDDD_MI350_ATOM/README.md" in family


def test_k3_example_is_not_registered_in_manifest() -> None:
    assert not (EXAMPLE / "examples.yaml").exists()
    for path in manifest_paths():
        assert "Kimi_K3_SDDD" not in path.read_text(encoding="utf-8"), path
