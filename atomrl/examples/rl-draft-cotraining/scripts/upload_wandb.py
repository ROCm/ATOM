# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Retroactively upload an AtomRL trainer log to Weights & Biases."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import parse_log


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path.parent,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def safe_environment(config_path: Path, log_path: Path) -> dict[str, str]:
    """Describe the upload environment without claiming it trained the run."""
    return {
        "upload_commit": _git_commit(config_path),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config_sha256": _sha256(config_path),
        "log_sha256": _sha256(log_path),
    }


def _config_payload(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except (ImportError, ValueError):
        return {"raw_yaml": text}


def _training_metadata(
    metadata_path: Path, config_path: Path, log_path: Path
) -> dict[str, Any]:
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("training metadata must be a JSON object")
    for key, path in (("log_sha256", log_path), ("config_sha256", config_path)):
        if key not in payload:
            raise ValueError(f"training metadata is missing {key}")
        actual = _sha256(path)
        if payload[key] != actual:
            raise ValueError(
                f"{key} mismatch: metadata has {payload[key]}, file has {actual}"
            )
    return payload


def upload(
    *,
    project: str,
    group: str,
    name: str,
    log_path: Path,
    config_path: Path,
    summary_path: Path,
    environment: dict[str, Any] | None = None,
    metadata_path: Path | None = None,
    run_id: str | None = None,
) -> None:
    """Upload callback scalars, metadata, summary, and the immutable raw log."""
    upload_environment = environment or safe_environment(config_path, log_path)
    if "git_commit" in upload_environment:
        upload_environment = dict(upload_environment)
        upload_environment["upload_commit"] = upload_environment.pop("git_commit")
    training_provenance: dict[str, Any] | str = "unknown"
    if metadata_path is not None:
        training_provenance = _training_metadata(metadata_path, config_path, log_path)
    import wandb

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    init_kwargs: dict[str, Any] = {
        "project": project,
        "group": group,
        "name": name,
        "config": {
            "training_config": _config_payload(config_path),
            "training_provenance": training_provenance,
            "upload_environment": upload_environment,
        },
    }
    if run_id is not None:
        init_kwargs.update(id=run_id, resume="allow")
    run = wandb.init(**init_kwargs)
    run.config.update(
        {
            "training_provenance": training_provenance,
            "upload_environment": upload_environment,
        },
        allow_val_change=True,
    )
    for row in parse_log(log_path):
        step = int(row["step"])
        values = dict(row["scalars"])
        values["train/global_step"] = step
        run.log(values, step=step, commit=True)
    if isinstance(summary, dict):
        run.summary.update(summary)

    artifact = wandb.Artifact(
        name=f"{name}-raw-trainer-log",
        type="trainer-log",
        metadata={
            "sha256": _sha256(log_path),
            "config_sha256": _sha256(config_path),
            "training_provenance": (
                "verified-metadata" if metadata_path is not None else "unknown"
            ),
        },
    )
    artifact.add_file(str(log_path), name="trainer.log")
    artifact.add_file(str(config_path), name="config.yaml")
    artifact.add_file(str(summary_path), name="summary.json")
    if metadata_path is not None:
        artifact.add_file(str(metadata_path), name="metadata.json")
    run.log_artifact(artifact)
    run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument(
        "--metadata",
        type=Path,
        help="training-time JSON metadata with matching config/log SHA-256 values",
    )
    parser.add_argument(
        "--run-id",
        help="existing W&B run ID to update with resume='allow'",
    )
    args = parser.parse_args()
    upload(
        project=args.project,
        group=args.group,
        name=args.name,
        log_path=args.log,
        config_path=args.config,
        summary_path=args.summary,
        metadata_path=args.metadata,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
