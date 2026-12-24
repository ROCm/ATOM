# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""tools/qwen38_ple_fp8/merge_ple_fp8.py on tiny checkpoints (CPU only)."""

import importlib.util
import json
import os
import re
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
        (root / file).parent.mkdir(parents=True, exist_ok=True)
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
    # refused before the inputs are read: a source the preflight would refuse
    # does not get that far
    index = json.loads((src / tool.INDEX).read_text())
    index["weight_map"].pop(SHARDS[2])
    (src / tool.INDEX).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="must be new or empty"):
        tool.merge(str(base), str(src), str(out))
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
    assert not out.exists()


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
    assert not out.exists()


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
    assert not out.exists()


def test_merge_refuses_fp8_rows_shaped_unlike_the_base(checkpoints, tmp_path):
    """ATOM's loader rejects a shard whose shape is not the base's; the merge
    refuses it from the headers instead of writing the output first."""
    base, _, out, _, fp8 = checkpoints
    bad = tmp_path / "bad"
    tensors = {**dict(zip(SHARDS, fp8)), SCALE: torch.ones(1)}
    tensors[SHARDS[1]] = torch.zeros(4, 4, dtype=torch.float8_e4m3fn)
    _write(bad, {"z.safetensors": tensors}, {})
    with pytest.raises(
        ValueError, match=r"shape \(4, 4\) differs from --base \(4, 8\)"
    ):
        tool.merge(str(base), str(bad), str(out))
    assert not out.exists()


def test_merge_refuses_two_ngram_tables(tmp_path):
    """Two n-gram prefixes, each with its own scale: not the one table the
    tool knows how to take."""
    other = f"{P.replace('layers.1', 'layers.2')}"
    names = SHARDS + [f"{other}.shard_{i}.weight" for i in range(3)]
    base = tmp_path / "base"
    _write(
        base,
        {"a.safetensors": {n: torch.zeros(4, 8, dtype=torch.bfloat16) for n in names}},
        {},
    )
    src = tmp_path / "src"
    _write(
        src,
        {
            "z.safetensors": {
                **{n: torch.zeros(4, 8, dtype=torch.float8_e4m3fn) for n in names},
                SCALE: torch.ones(1),
                f"{other}.weight_scale": torch.ones(1),
            }
        },
        {},
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="expected one n-gram weight_scale"):
        tool.merge(str(base), str(src), str(out))
    assert not out.exists()


def test_merge_refuses_a_base_without_the_table(checkpoints, tmp_path):
    _, src, out, other, _ = checkpoints
    plain = tmp_path / "plain"
    _write(plain, {"a.safetensors": other}, {})
    with pytest.raises(ValueError, match="no PLE n-gram shards"):
        tool.merge(str(plain), str(src), str(out))

    assert not out.exists()


@pytest.mark.parametrize("out_exists", [False, True])
def test_a_refused_merge_writes_nothing_and_a_retry_succeeds(
    checkpoints, tmp_path, out_exists
):
    """The FP8 source is checked (from its headers) before `out` is touched,
    so the retry with a fixed source runs into a new or empty `out`."""
    base, src, out, _, fp8 = checkpoints
    if out_exists:
        out.mkdir()
    bad = tmp_path / "bad"
    _write(
        bad,
        {
            "z.safetensors": {
                **dict(zip(SHARDS[:2], fp8)),
                SHARDS[2]: torch.zeros(4, 8, dtype=torch.bfloat16),
                SCALE: torch.ones(1),
            }
        },
        {},
    )
    with pytest.raises(ValueError, match="expected float8_e4m3fn rows"):
        tool.merge(str(base), str(bad), str(out))
    assert out.exists() == out_exists and not (out_exists and os.listdir(out))
    tool.merge(str(base), str(src), str(out))
    assert set(_load(out)) >= set(SHARDS)


def test_a_source_missing_an_indexed_tensor_is_refused_before_writing(
    checkpoints, tmp_path
):
    base, _, out, _, fp8 = checkpoints
    bad = tmp_path / "bad"
    _write(bad, {"z.safetensors": {**dict(zip(SHARDS, fp8)), SCALE: torch.ones(1)}}, {})
    index = json.loads((bad / tool.INDEX).read_text())
    index["weight_map"][SCALE] = "w.safetensors"
    save_file({"other": torch.ones(1)}, str(bad / "w.safetensors"))
    (bad / tool.INDEX).write_text(json.dumps(index))
    with pytest.raises(
        ValueError, match=re.escape(f"{bad}/w.safetensors: lacks {SCALE}")
    ):
        tool.merge(str(base), str(bad), str(out))
    assert not out.exists()


def test_a_base_missing_an_indexed_tensor_is_refused_before_writing(checkpoints):
    """The --base side of the header check: its index names a tensor that
    its file does not hold."""
    base, src, out, _, _ = checkpoints
    index = json.loads((base / tool.INDEX).read_text())
    index["weight_map"]["mtp.extra.weight"] = "c.safetensors"
    (base / tool.INDEX).write_text(json.dumps(index))
    with pytest.raises(
        ValueError,
        match=re.escape(f"{base}/c.safetensors: lacks ['mtp.extra.weight']"),
    ):
        tool.merge(str(base), str(src), str(out))
    assert not out.exists()


@pytest.mark.parametrize("out_exists", [False, True])
def test_a_merge_failing_while_writing_removes_what_it_wrote(
    checkpoints, monkeypatch, out_exists
):
    base, src, out, _, _ = checkpoints
    if out_exists:
        out.mkdir()
    import safetensors.torch

    real = safetensors.torch.save_file
    calls = []

    def disk_full(tensors, path, metadata=None):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("No space left on device")
        real(tensors, path, metadata=metadata)

    monkeypatch.setattr(safetensors.torch, "save_file", disk_full)
    with pytest.raises(OSError, match="No space left"):
        tool.merge(str(base), str(src), str(out))
    assert out.exists() == out_exists and not (out_exists and os.listdir(out))
    monkeypatch.setattr(safetensors.torch, "save_file", real)
    tool.merge(str(base), str(src), str(out))
    assert set(_load(out)) >= set(SHARDS)


def _as_hub_snapshot(ckpt: Path, cache: Path) -> Path:
    """Move `ckpt`'s files into `cache/blobs` and leave a snapshot directory of
    relative symlinks to them, as a Hugging Face cache does."""
    blobs = cache / "blobs"
    blobs.mkdir(parents=True)
    snapshot = cache / "snapshots" / "rev"
    for i, path in enumerate(sorted(p for p in ckpt.rglob("*") if p.is_file())):
        rel = path.relative_to(ckpt)
        blob = blobs / f"h{i}"
        path.rename(blob)
        link = snapshot / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
    return snapshot


def test_merge_from_a_hub_cache_snapshot(checkpoints, tmp_path):
    """A snapshot of relative symlinks: weights are hard-linked to the blobs,
    the other files copied, and `out` holds no symlink."""
    base, src, out, other, fp8 = checkpoints
    (base / "chat_template.jinja").write_text("template")
    (base / "processor").mkdir()
    (base / "processor" / "preprocessor_config.json").write_text('{"p": 1}')
    snapshot = _as_hub_snapshot(base, tmp_path / "hub")
    assert os.path.islink(snapshot / "c.safetensors")
    tool.merge(str(snapshot), str(src), str(out))
    for path in out.rglob("*"):
        assert not path.is_symlink(), path
    # every output file opens
    tensors = _load(out)
    assert set(tensors) == set(SHARDS) | {SCALE} | set(other)
    for name, value in other.items():
        assert torch.equal(tensors[name], value)
    for name, rows in zip(SHARDS, fp8):
        assert torch.equal(tensors[name].view(torch.uint8), rows.view(torch.uint8))
    files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    for rel in files - {tool.INDEX, "config.json"}:
        if not rel.endswith(".safetensors"):
            assert (out / rel).read_bytes() == (snapshot / rel).read_bytes(), rel
    assert json.loads((out / "config.json").read_text())["ple_embedding_dtype"] == (
        "float8_e4m3fn"
    )
    assert os.path.samefile(
        out / "c.safetensors", os.path.realpath(snapshot / "c.safetensors")
    )
    # a copied file edited in `out` leaves the base (and its blob) as it was
    for rel in ("chat_template.jinja", "processor/preprocessor_config.json"):
        assert not os.path.samefile(out / rel, snapshot / rel)
    (out / "chat_template.jinja").write_text("edited")
    assert (snapshot / "chat_template.jinja").read_text() == "template"


def test_merge_copies_extra_files_in_subdirectories(checkpoints, tmp_path):
    """Non-weight files under subdirectories keep their relative paths (hidden
    directories are skipped); an --fp8-source may index nested files."""
    base, _, out, other, fp8 = checkpoints
    (base / "processor").mkdir()
    (base / "processor" / "config.json").write_text('{"p": 1}')
    (base / ".cache").mkdir()
    (base / ".cache" / "lock").write_text("")
    src = tmp_path / "nested_src"
    _write(
        src,
        {"fp8/y.safetensors": {**dict(zip(SHARDS, fp8)), SCALE: torch.ones(1)}},
        {},
    )
    tool.merge(str(base), str(src), str(out))
    assert set(_load(out)) == set(SHARDS) | {SCALE} | set(other)
    assert (out / "processor" / "config.json").read_text() == '{"p": 1}'
    assert not os.path.samefile(
        out / "processor/config.json", base / "processor/config.json"
    )
    assert not (out / ".cache").exists()


def test_merge_refuses_base_weights_in_a_subdirectory(checkpoints):
    """ATOM loads only top-level *.safetensors; a nested --base entry would
    leave its tensors uninitialized, so it is refused before writing."""
    base, src, out, _, _ = checkpoints
    (base / "mtp").mkdir()
    (base / "c.safetensors").rename(base / "mtp" / "c.safetensors")
    index = json.loads((base / tool.INDEX).read_text())
    index["weight_map"]["mtp.fc.weight"] = "mtp/c.safetensors"
    (base / tool.INDEX).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="in a subdirectory"):
        tool.merge(str(base), str(src), str(out))
    assert not out.exists()


@pytest.mark.parametrize(
    "config, error, match",
    [
        (None, ValueError, "no config.json"),
        ("[1]", TypeError, "expected a JSON object"),
        ("{", ValueError, "Expecting"),
    ],
)
def test_merge_refuses_a_base_config_that_is_not_an_object(
    checkpoints, monkeypatch, config, error, match
):
    """Read and checked before `out` is created, not after the table is
    written."""
    base, src, out, _, _ = checkpoints
    import safetensors.torch

    def no_write(*args, **kwargs):
        raise AssertionError("wrote a file before refusing")

    monkeypatch.setattr(safetensors.torch, "save_file", no_write)
    if config is None:
        (base / "config.json").unlink()
    else:
        (base / "config.json").write_text(config)
    with pytest.raises(error, match=match):
        tool.merge(str(base), str(src), str(out))
    assert not out.exists()


@pytest.mark.parametrize("out_exists", [False, True])
def test_a_failed_copy_removes_subdirectories(checkpoints, monkeypatch, out_exists):
    """`out` has a subdirectory for an extra file when the copy fails; it
    goes too, so a retry finds `out` new or empty."""
    base, src, out, _, _ = checkpoints
    (base / "processor").mkdir()
    (base / "processor" / "config.json").write_text('{"p": 1}')
    if out_exists:
        out.mkdir()
    real = tool.shutil.copy2

    def disk_full(src_path, dst_path):
        if "processor" in str(dst_path):
            assert os.path.isdir(os.path.dirname(dst_path))
            raise OSError("No space left on device")
        return real(src_path, dst_path)

    monkeypatch.setattr(tool.shutil, "copy2", disk_full)
    with pytest.raises(OSError, match="No space left"):
        tool.merge(str(base), str(src), str(out))
    assert out.exists() == out_exists and not (out_exists and os.listdir(out))
    monkeypatch.setattr(tool.shutil, "copy2", real)
    tool.merge(str(base), str(src), str(out))
    assert (out / "processor" / "config.json").exists()


def test_merge_into_a_subdirectory_of_the_base_does_not_copy_itself(checkpoints):
    base, src, _, _, _ = checkpoints
    out = base / "merged"
    tool.merge(str(base), str(src), str(out))
    assert not (out / "merged").exists()
    assert (out / "tokenizer.json").exists()


@pytest.mark.parametrize(
    "entry", ["../outside.safetensors", "..", "w/../..", "/abs.safetensors"]
)
@pytest.mark.parametrize("side", ["base", "fp8_source"])
def test_merge_refuses_an_index_entry_outside_the_checkpoint(checkpoints, entry, side):
    base, src, out, _, _ = checkpoints
    root, name = (base, "mtp.fc.weight") if side == "base" else (src, SCALE)
    index = json.loads((root / tool.INDEX).read_text())
    index["weight_map"][name] = entry
    (root / tool.INDEX).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="outside the checkpoint"):
        tool.merge(str(base), str(src), str(out))
    assert not out.exists()


def test_link_never_copies_over_an_existing_file(tmp_path):
    """A destination that already exists (another merge's hard link) is not
    rewritten through its link."""
    scratch = tmp_path / "scratch"
    scratch.write_text("theirs")
    dst = tmp_path / "dst"
    os.link(scratch, dst)
    src = tmp_path / "src"
    src.write_text("ours")
    with pytest.raises(FileExistsError):
        tool._link(str(src), str(dst))
    assert scratch.read_text() == "theirs"


def test_a_second_merge_into_the_same_output_is_refused(checkpoints):
    """The lock file of a merge in progress refuses another one; it neither
    links over the first one's files nor clears them."""
    base, src, out, _, _ = checkpoints
    out.mkdir()
    (out / tool.LOCK).write_text("")
    with pytest.raises(ValueError, match="another merge is writing it"):
        tool._reserve(str(out))
    assert os.listdir(out) == [tool.LOCK]
    # a finished merge leaves no lock behind
    (out / tool.LOCK).unlink()
    tool.merge(str(base), str(src), str(out))
    assert not (out / tool.LOCK).exists()


def test_reserve_refuses_an_output_filled_before_its_lock(tmp_path):
    """A merge that wins the lock after another one finished into the same
    `out` refuses it and leaves the finished output as it was."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "c.safetensors").write_text("finished")
    with pytest.raises(ValueError, match="must be new or empty"):
        tool._reserve(str(out))
    assert os.listdir(out) == ["c.safetensors"]
    assert (out / "c.safetensors").read_text() == "finished"


def test_merge_of_a_base_config_without_text_config(checkpoints):
    """A flat config gains the dtype at the top level only."""
    base, src, out, _, _ = checkpoints
    (base / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
    tool.merge(str(base), str(src), str(out))
    assert json.loads((out / "config.json").read_text()) == {
        "model_type": "qwen4_exp",
        "ple_embedding_dtype": "float8_e4m3fn",
    }
