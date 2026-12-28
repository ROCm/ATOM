# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Weight sync copies config and tokenizer files from a local dir or the HF cache."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from atomrl.trainer.rl_trainer import _hf_metadata_dir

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
