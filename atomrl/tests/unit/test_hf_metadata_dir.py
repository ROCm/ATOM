# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Weight sync copies config and tokenizer files from a local dir or the HF cache."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from atomrl.trainer.rl_trainer import _hf_metadata_dir, _place_hf_metadata

FILES = ["config.json", "tokenizer.json"]


def test_local_directory_is_used_as_is(tmp_path: Path) -> None:
    assert _hf_metadata_dir(str(tmp_path), FILES) == tmp_path


def test_hub_id_resolves_to_the_cached_snapshot(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def snapshot_download(repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns))
        return str(tmp_path)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    assert _hf_metadata_dir("Qwen/Qwen3-0.6B", FILES) == tmp_path
    assert calls == [("Qwen/Qwen3-0.6B", FILES)]


def test_unresolvable_hub_id_falls_back_to_the_name(monkeypatch) -> None:
    def snapshot_download(repo_id, allow_patterns):
        raise OSError("offline and not cached")

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    assert _hf_metadata_dir("Qwen/Qwen3-0.6B", FILES) == Path("Qwen/Qwen3-0.6B")


def test_metadata_goes_in_over_a_read_only_copy_and_another_models_goes(
    tmp_path: Path,
) -> None:
    """The sync directory outlives a run: an earlier one copied a read-only tokenizer in and left
    a vocab.json this model has not got. Synced twice from a read-only source, the tokenizer goes
    in writable each time, and the stale file goes."""
    src, sync = tmp_path / "model", tmp_path / "sync"
    src.mkdir()
    sync.mkdir()
    (src / "tokenizer.json").write_text("this model's")
    (sync / "tokenizer.json").write_text("an earlier run's")
    (sync / "vocab.json").write_text("another model's")
    for path in (src / "tokenizer.json", sync / "tokenizer.json"):
        path.chmod(0o444)

    for _ in range(2):
        _place_hf_metadata(src, sync, ["tokenizer.json", "vocab.json"])

    assert (sync / "tokenizer.json").read_text() == "this model's"
    assert (sync / "tokenizer.json").stat().st_mode & 0o200
    assert not (sync / "vocab.json").exists()
