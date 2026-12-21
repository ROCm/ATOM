# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""tools/qwen38_ple_fp8/merge_ple_fp8.py on tiny checkpoints (CPU only)."""

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_TOOL = Path(__file__).resolve().parents[1] / "tools/qwen38_ple_fp8/merge_ple_fp8.py"
_spec = importlib.util.spec_from_file_location("merge_ple_fp8", _TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

P = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
SHARDS = [f"{P}.shard_{i}.weight" for i in range(3)]
SCALE = f"{P}.weight_scale"


def _write(root: Path, files: dict, config: dict) -> None:
    root.mkdir()
    weight_map = {}
    for file, tensors in files.items():
        save_file(tensors, str(root / file), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, file))
    metadata = {"total_size": 1, "note": "kept"}
    (root / tool.INDEX).write_text(
        json.dumps({"metadata": metadata, "weight_map": weight_map})
    )
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text("{}")


@pytest.fixture
def checkpoints(tmp_path):
    g = torch.Generator().manual_seed(0)
    bf16 = [torch.randn(4, 8, generator=g, dtype=torch.bfloat16) for _ in SHARDS]
    other = {
        "model.language_model.layers.1.mlp.weight": torch.randn(2, 2, generator=g),
        "mtp.fc.weight": torch.randn(2, 2, generator=g, dtype=torch.bfloat16),
    }
    base = tmp_path / "base"
    _write(
        base,
        {
            "a.safetensors": {
                "model.language_model.layers.1.mlp.weight": other[
                    "model.language_model.layers.1.mlp.weight"
                ],
                SHARDS[0]: bf16[0],
            },
            "b.safetensors": {SHARDS[1]: bf16[1], SHARDS[2]: bf16[2]},
            "c.safetensors": {"mtp.fc.weight": other["mtp.fc.weight"]},
        },
        {"model_type": "qwen4_exp", "text_config": {"ple_embed_dim": 8}},
    )
    fp8 = [b.float().to(torch.float8_e4m3fn) for b in bf16]
    src = tmp_path / "src"
    _write(
        src,
        {
            # the FP8 checkpoint quantizes its MTP too: never taken
            "x.safetensors": {
                SHARDS[0]: fp8[0],
                "mtp.fc.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn),
            },
            "y.safetensors": {
                SHARDS[1]: fp8[1],
                SHARDS[2]: fp8[2],
                SCALE: torch.tensor([0.5], dtype=torch.bfloat16),
            },
        },
        {"model_type": "qwen4_exp"},
    )
    return base, src, tmp_path / "out", other, fp8


def _load(out: Path) -> dict:
    weight_map = json.loads((out / tool.INDEX).read_text())["weight_map"]
    tensors = {}
    for file in sorted(set(weight_map.values())):
        with safe_open(str(out / file), "pt") as f:
            for name in sorted(f.keys()):
                assert name not in tensors, f"{name} stored twice"
                tensors[name] = f.get_tensor(name)
    # what the loader reads is exactly the index
    assert set(tensors) == set(weight_map)
    return tensors


def test_merge_takes_only_the_fp8_table(checkpoints, monkeypatch):
    base, src, out, other, fp8 = checkpoints
    # 3 shards and the scale over two output files
    monkeypatch.setattr(tool, "SHARDS_PER_FILE", 2)
    assert (
        tool.main(["--base", str(base), "--fp8-source", str(src), "--out", str(out)])
        == 0
    )
    tensors = _load(out)
    assert set(tensors) == set(SHARDS) | {SCALE} | set(other)
    for name, rows in zip(SHARDS, fp8):
        assert tensors[name].dtype == torch.float8_e4m3fn
        assert torch.equal(tensors[name].view(torch.uint8), rows.view(torch.uint8))
    assert tensors[SCALE].item() == 0.5
    for name, value in other.items():  # the base's, BF16 MTP included
        assert tensors[name].dtype == value.dtype and torch.equal(tensors[name], value)
    # the file without n-gram rows is linked, not a symlink; the shard-only file is gone
    assert not os.path.islink(out / "c.safetensors")
    assert os.path.samefile(out / "c.safetensors", base / "c.safetensors")
    assert not (out / "b.safetensors").exists()
    index = json.loads((out / tool.INDEX).read_text())
    assert sorted(set(index["weight_map"].values())) == [
        "a-nople.safetensors",
        "c.safetensors",
        "ple-fp8-000.safetensors",
        "ple-fp8-001.safetensors",
    ]
    # the base's total_size no longer holds; the rest of its metadata is kept
    assert index["metadata"] == {"note": "kept"}
    assert (out / "tokenizer.json").exists()
    config = json.loads((out / "config.json").read_text())
    assert config["ple_embedding_dtype"] == "float8_e4m3fn"
    assert config["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"


def test_merge_copies_when_it_cannot_link(checkpoints, monkeypatch):
    base, src, out, other, _ = checkpoints

    def cross_device(src_path, dst_path):
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr(tool.os, "link", cross_device)
    tool.merge(str(base), str(src), str(out))
    assert not os.path.samefile(out / "c.safetensors", base / "c.safetensors")
    assert torch.equal(_load(out)["mtp.fc.weight"], other["mtp.fc.weight"])
    assert (out / "tokenizer.json").read_text() == "{}"


def test_merge_refuses_a_non_empty_output_directory(checkpoints):
    base, src, out, _, _ = checkpoints
    out.mkdir()
    (out / "c.safetensors").write_text("stale")
    with pytest.raises(ValueError, match="must be new or empty"):
        tool.merge(str(base), str(src), str(out))
    with pytest.raises(ValueError, match="must be new or empty"):
        tool.merge(str(base), str(src), str(base))
    assert (out / "c.safetensors").read_text() == "stale"


@pytest.mark.parametrize(
    "clash",
    ["a-nople.safetensors", "ple-fp8-000.safetensors", "./ple-fp8-000.safetensors"],
)
def test_merge_refuses_a_base_file_named_like_its_output(checkpoints, tmp_path, clash):
    _, src, out, other, _ = checkpoints
    named = tmp_path / "named"
    _write(
        named,
        {
            # a.safetensors mixes a shard with another tensor: rewritten as a-nople
            "a.safetensors": {
                SHARDS[0]: torch.zeros(4, 8, dtype=torch.bfloat16),
                "model.language_model.layers.1.mlp.weight": torch.zeros(2, 2),
            },
            "b.safetensors": {
                n: torch.zeros(4, 8, dtype=torch.bfloat16) for n in SHARDS[1:]
            },
            clash: {"mtp.fc.weight": other["mtp.fc.weight"]},
        },
        {},
    )
    with pytest.raises(ValueError, match="named like the tool's output"):
        tool.merge(str(named), str(src), str(out))
    assert not out.exists()


def test_merge_refuses_mismatched_shards(checkpoints):
    base, src, out, _, _ = checkpoints
    index = json.loads((src / tool.INDEX).read_text())
    index["weight_map"].pop(SHARDS[2])
    (src / tool.INDEX).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="name their n-gram shards differently"):
        tool.merge(str(base), str(src), str(out))


def test_merge_refuses_non_fp8_rows(checkpoints, tmp_path):
    base, _, out, _, _ = checkpoints
    bad = tmp_path / "bad"
    _write(
        bad,
        {
            "z.safetensors": {
                **{n: torch.zeros(4, 8, dtype=torch.bfloat16) for n in SHARDS},
                SCALE: torch.ones(1),
            }
        },
        {},
    )
    with pytest.raises(ValueError, match="expected float8_e4m3fn rows"):
        tool.merge(str(base), str(bad), str(out))


@pytest.mark.parametrize(
    "scales, match",
    [
        ({}, "expected one n-gram weight_scale"),
        ({f"{P}.shard_0.weight_scale": torch.ones(1)}, "expected one n-gram"),
        (
            {SCALE: torch.ones(1), f"{P}.shard_0.weight_scale": torch.ones(1)},
            "expected one n-gram weight_scale",
        ),
        ({SCALE: torch.ones(2)}, "expected a per-tensor scale"),
    ],
)
def test_merge_refuses_a_scale_that_is_not_per_tensor(
    checkpoints, tmp_path, scales, match
):
    base, _, out, _, fp8 = checkpoints
    tensors = {**dict(zip(SHARDS, fp8)), **scales}
    bad = tmp_path / "bad"
    _write(bad, {"z.safetensors": tensors}, {})
    with pytest.raises(ValueError, match=match):
        tool.merge(str(base), str(bad), str(out))


def test_merge_refuses_a_base_without_the_table(checkpoints, tmp_path):
    _, src, out, other, _ = checkpoints
    plain = tmp_path / "plain"
    _write(plain, {"a.safetensors": other}, {})
    with pytest.raises(ValueError, match="no PLE n-gram shards"):
        tool.merge(str(plain), str(src), str(out))
