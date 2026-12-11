# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run directories, attempts, the manifest's snapshot and redaction, and provenance."""

from __future__ import annotations

import json
import os
import re

from atomrl.insight.api.context import ATTEMPT_MARKER
from atomrl.insight.core.manifest import (
    REDACTED,
    Manifest,
    close_attempt,
    config_hash,
    config_snapshot,
    dataset_fingerprint,
    dataset_hash,
    generate_run_id,
    open_attempt,
    package_versions,
    process_identity,
    redact,
    write_json_atomic,
)


def test_run_ids_are_safe_directory_names() -> None:
    assert re.fullmatch(
        r"my-run-dapo-\d{8}T\d{6}Z-[0-9a-f]{4}", generate_run_id("my run/dapo")
    )
    assert re.fullmatch(r"atomrl-\d{8}T\d{6}Z-[0-9a-f]{4}", generate_run_id("///"))


def test_an_existing_run_continues_as_the_next_attempt(tmp_path) -> None:
    first = open_attempt(tmp_path, "run")
    second = open_attempt(tmp_path, "run")
    assert (first.attempt_id, second.attempt_id) == (0, 1)
    close_attempt(first, "failed")
    info = json.loads((tmp_path / "run" / "run.json").read_text())
    assert [a["state"] for a in info["attempts"]] == ["failed", "running"]
    assert second.attempt_dir.is_dir() and second.attempt_dir.name == "1"


def test_atomic_writes_leave_no_temporary_files(tmp_path) -> None:
    path = tmp_path / "health.json"
    for value in range(20):
        write_json_atomic(path, {"value": value})
    assert json.loads(path.read_text()) == {"value": 19}
    assert os.listdir(tmp_path) == ["health.json"]


def test_snapshot_is_allowlisted_and_redacted() -> None:
    config = {
        "policy": {"model_name": "Qwen3", "hf_token": "abc"},
        "logger": {"wandb": {"api_key": "k", "project": "p"}},
        "secret_free": {"x": 1},
    }
    snapshot = config_snapshot(
        config, ["policy.model_name", "logger.wandb", "missing.key"]
    )
    assert snapshot == {
        "policy.model_name": "Qwen3",
        "logger.wandb": {"api_key": REDACTED, "project": "p"},
        "missing.key": None,
    }
    assert redact(config)["policy"]["hf_token"] == REDACTED


def test_config_hash_is_order_independent_and_ignores_secrets() -> None:
    a = {"x": 1, "y": {"z": 2}, "token": "one"}
    b = {"y": {"z": 2}, "x": 1, "token": "two"}
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash({"x": 2, "y": {"z": 2}})


def test_settings_that_only_mention_a_credential_are_kept() -> None:
    def config(max_tokens: int) -> dict:
        return {
            "policy": {
                "max_token_len_per_gpu": max_tokens,
                "tokenizer": "Qwen3",
                "generation": {"vllm_cfg": {"max_num_batched_tokens": 8192}},
                "hf_token": "hf_secret",
            },
            "logger": {"wandb_api_key": "k", "author": "me"},
            "client_secret": "x",
            "db_password": "y",
        }

    clean = redact(config(8192))
    assert clean["policy"]["max_token_len_per_gpu"] == 8192
    assert clean["policy"]["tokenizer"] == "Qwen3"
    assert clean["policy"]["generation"]["vllm_cfg"]["max_num_batched_tokens"] == 8192
    assert clean["logger"]["author"] == "me"
    for secret in (
        clean["policy"]["hf_token"],
        clean["logger"]["wandb_api_key"],
        clean["client_secret"],
        clean["db_password"],
    ):
        assert secret == REDACTED
    assert config_hash(config(8192)) != config_hash(config(32768))


def test_each_attempt_has_its_own_token_in_its_marker(tmp_path) -> None:
    first = open_attempt(tmp_path, "run")
    second = open_attempt(tmp_path, "run")
    assert re.fullmatch(r"[0-9a-f]{32}", first.token) and first.token != second.token
    assert (first.attempt_dir / ATTEMPT_MARKER).read_text() == first.token


def test_dataset_fingerprint_and_hash(tmp_path) -> None:
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    (data / "a.parquet").write_bytes(b"aaa")
    (data / "sub" / "b.parquet").write_bytes(b"bb")
    info = dataset_fingerprint(str(data), "train")
    assert info["local"] and info["files"] == 2 and info["size_bytes"] == 5
    moved = tmp_path / "elsewhere"
    data.rename(moved)
    assert dataset_hash(str(moved)) is not None
    (moved / "a.parquet").write_bytes(b"aab")
    changed = dataset_hash(str(moved))
    (moved / "a.parquet").write_bytes(b"aaa")
    assert dataset_hash(str(moved)) != changed
    assert dataset_fingerprint("org/hub-dataset")["local"] is False
    assert dataset_hash("org/hub-dataset") is None


def test_manifest_sections_and_versions(tmp_path) -> None:
    manifest = Manifest(tmp_path, {"run_id": "r"})
    manifest.add_source("controller", {"pid": 1})
    manifest.add_artifact({"path": "profilers/rtl/x.db"})
    manifest.set_in("clocks", "host-b", {"offset_ns": 5})
    manifest.write()
    data = json.loads((tmp_path / "manifest.json").read_text())
    assert data["sources"]["controller"] == {"pid": 1}
    assert data["artifacts"] == [{"path": "profilers/rtl/x.db"}]
    assert data["schema_version"] == 1 and data["plugin_api_version"] == 1


def test_provenance_helpers() -> None:
    versions = package_versions(["pytest", "surely-not-installed-package"])
    assert versions["pytest"] and versions["surely-not-installed-package"] is None
    identity = process_identity()
    assert identity["pid"] == os.getpid() and identity["host"]
    if os.path.exists("/proc/self/stat"):
        assert identity["start_ticks"] > 0
