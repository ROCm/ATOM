# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import itertools
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import require_gpu_stack
from safetensors.torch import save_file

from atom.config import get_hf_config
from atom.model_loader import weight_utils
from atom.model_loader.weight_utils import safetensors_weight_map
from atom.models.deepseek_v41.weights import (
    CheckpointReader,
    WeightSpec,
    build_weight_manifest,
    checkpoint_schema,
    draft_linears_converted,
)

from .reference import FIXTURES, FP4PTPC_QUANTIZATION, fp4ptpc_config


@pytest.fixture(scope="module")
def schema():
    return checkpoint_schema(get_hf_config(str(FIXTURES)))


def test_source_schema_and_explicit_owner_slices(schema):
    assert len(schema) == 96085
    assert "layers.3.attn.compressor.wkv.weight" not in schema
    assert "layers.24.attn.indexer.wk.weight" not in schema
    assert "layers.24.attn.indexer.wq_b.weight" in schema
    assert "mtp.0.markov_head.embed.weight" not in schema
    assert "mtp.2.markov_head.embed.weight" in schema
    manifest = build_weight_manifest(schema, tp_rank=7, tp_size=8, ep_rank=7, ep_size=8)
    entries = {e.source.name: e for e in manifest}
    assert len(entries) == len(schema)
    assert entries["layers.0.ffn.experts.0.w1.weight"].action == "skip"
    assert entries["layers.0.ffn.experts.383.w1.weight"].shape == (2304, 2560)
    assert entries["layers.0.ffn.shared_experts.w1.scale"].shape == (9, 160)
    assert entries["layers.0.ffn.shared_experts.w2.scale"].shape == (160, 9)
    assert entries["layers.0.attn.wq_b.scale"].start == 896
    assert entries["layers.2.attn.indexer.wq_b.weight"].axis is None
    assert entries["layers.1.engram.embed.weight"].action == "host"
    assert entries["layers.0.attn.wo_a.scale"].action == "dequant_scale"
    assert entries["mtp.2.norm.weight"].reason == "draft explicitly excluded"
    assert entries["vision.norm.weight"].reason == "vision explicitly excluded"
    tp_only = {
        e.source.name: e for e in build_weight_manifest(schema, tp_rank=7, tp_size=8)
    }
    assert tp_only["layers.0.ffn.experts.383.w2.weight"].shape == (5120, 144)
    assert tp_only["layers.0.ffn.experts.383.w2.scale"].shape == (5120, 9)
    with pytest.raises(ValueError, match="TP partition"):
        build_weight_manifest(schema, tp_size=16)


def test_fp4ptpc_schema_converts_exactly_the_published_linears(schema):
    """The published conversion: every native 32x32 FP8 linear except the
    manifest's keep rules (`mtp.`, `.wo_a`; the engram tables are 1x32), 290
    of them, each with an F32 per-row scale instead of its e8m0 blocks."""
    ptpc = checkpoint_schema(fp4ptpc_config())
    converted = {
        n.removesuffix(".weight_scale") for n in ptpc if n.endswith(".weight_scale")
    }
    native_32x32 = {
        n.removesuffix(".scale")
        for n, spec in schema.items()
        if n.endswith(".scale") and spec.block == (32, 32)
    }
    kept = {n for n in native_32x32 if n.startswith("mtp.") or n.endswith(".wo_a")}
    assert len(converted) == 290
    assert converted == native_32x32 - kept
    assert len(ptpc) == len(schema)
    for name in (
        "layers.0.attn.wq_a",
        "layers.0.attn.wkv",
        "layers.0.attn.wq_b",
        "layers.0.attn.wo_b",
        "layers.2.attn.indexer.wq_b",
        "layers.0.ffn.shared_experts.w2",
        "layers.1.engram.wkv",
    ):
        weight, scale = ptpc[name + ".weight"], ptpc[name + ".weight_scale"]
        assert weight.dtype == "F8_E4M3" and weight.block is None
        assert scale.dtype == "F32" and scale.shape == (weight.shape[0], 1)
        assert name + ".scale" not in ptpc
    for name in (
        "layers.0.attn.wo_a.scale",
        "layers.0.ffn.experts.0.w1.scale",
        "layers.1.engram.embed.scale",
        "mtp.0.attn.wq_a.scale",
        "mtp.0.ffn.shared_experts.w1.scale",
        "mtp.0.main_proj.scale",
    ):
        assert ptpc[name].dtype == "F8_E8M0"
    entries = {
        e.source.name: e for e in build_weight_manifest(ptpc, tp_rank=3, tp_size=4)
    }
    column = entries["layers.0.attn.wq_b.weight_scale"]
    assert (column.shape, column.start) == ((8192, 1), 3 * 8192)
    # A row-parallel weight splits K; its per-row scale is every rank's whole.
    row = entries["layers.0.attn.wo_b.weight_scale"]
    assert (row.axis, row.shape, row.action) == (None, (5120, 1), "load")
    assert row.target == "layers.0.attn.wo_b.weight_scale"


@pytest.mark.parametrize(
    "variable", ["ATOM_DSV41_REFERENCE", "ATOM_DSV41_FP4PTPC_REFERENCE"]
)
def test_published_headers_match_generated_schema(variable):
    """A checkpoint directory's headers against the schema its own config
    (and so its own format) generates."""
    directory = os.environ.get(variable)
    if not directory:
        pytest.skip(f"Set {variable} for complete checkpoint validation")
    config = get_hf_config(directory)
    assert config.fp4ptpc == (variable == "ATOM_DSV41_FP4PTPC_REFERENCE")
    with CheckpointReader(directory, checkpoint_schema(config)) as reader:
        assert len(reader.weight_map) == 96085
        assert not reader._handles  # Header validation never maps table payloads.


def _checkpoint(tmp_path, tensors):
    weight_map = {}
    for i, (name, tensor) in enumerate(tensors.items()):
        shard = f"shard{i}.safetensors"
        # The `__metadata__` entry torch-saved shards carry.
        save_file({name: tensor}, tmp_path / shard, metadata={"format": "pt"})
        weight_map[name] = shard
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


def test_split_shard_reads_native_bytes_unconverted(tmp_path):
    torch.manual_seed(57)
    weights = {
        "linear.weight": torch.randn(64, 64).to(torch.float8_e4m3fn),
        "linear.scale": torch.tensor([[0.5, 0.25], [2.0, 4.0]]).to(
            torch.float8_e8m0fnu
        ),
        "wo_a.weight": torch.randn(64, 64).to(torch.float8_e4m3fn),
        "wo_a.scale": torch.tensor([[8.0, 0.25], [2.0, 1.0]]).to(torch.float8_e8m0fnu),
        "expert.weight": torch.randint(-128, 127, (64, 32), dtype=torch.int8),
        "expert.scale": torch.ones(64, 2).to(torch.float8_e8m0fnu),
    }
    specs = {}
    for name, tensor in weights.items():
        block = (1, 32) if name.startswith("expert") else (32, 32)
        dtype = (
            "F8_E8M0"
            if name.endswith("scale")
            else ("I8" if name.startswith("expert") else "F8_E4M3")
        )
        specs[name] = WeightSpec(
            name,
            tuple(tensor.shape),
            dtype,
            tp_axis=0,
            block=block,
            dequantize=name.startswith("wo_a"),
        )
    _checkpoint(tmp_path, weights)
    manifest = {
        entry.source.name: entry
        for entry in build_weight_manifest(specs, tp_rank=1, tp_size=2)
    }
    # Compared through uint8: the point is that a shard reaches the caller as
    # the checkpoint's own bytes, packed FP4 and e8m0 scales included, with no
    # dtype conversion on the way -- `copy_` between mismatched dtypes zeros
    # silently, so a conversion here would not announce itself later.
    with CheckpointReader(tmp_path, specs) as reader:
        for name in ("linear.weight", "wo_a.weight", "expert.weight", "wo_a.scale"):
            rows = 1 if name.endswith(".scale") else 32
            assert torch.equal(
                reader.read(manifest[name]).view(torch.uint8),
                weights[name][rows:].view(torch.uint8),
            ), name
    corrupted = {**specs, "absent.weight": WeightSpec("absent.weight", (1,), "BF16")}
    with pytest.raises(ValueError, match="Checkpoint schema mismatch"):
        CheckpointReader(tmp_path, corrupted)


def test_checkpoint_without_shard_index_maps_from_shard_headers(tmp_path):
    """A snapshot with every shard but no `model.safetensors.index.json` (a hub
    cache that skipped it) reads the same tensors as one that ships it."""
    prefix = "layers.1.engram.embed"
    values = (
        torch.arange(256, dtype=torch.float32).reshape(4, 64).to(torch.float8_e4m3fn)
    )
    scales = torch.ones(4, 2).to(torch.float8_e8m0fnu)
    weights = {
        prefix + ".weight": values,
        prefix + ".scale": scales,
        "linear.weight": torch.randn(64, 64).to(torch.float8_e4m3fn),
    }
    _checkpoint(tmp_path, weights)
    index = tmp_path / "model.safetensors.index.json"
    indexed = safetensors_weight_map(tmp_path)
    assert indexed == json.loads(index.read_text())["weight_map"]
    index.unlink()
    assert safetensors_weight_map(tmp_path) == indexed

    specs = {
        prefix
        + ".weight": WeightSpec(
            prefix + ".weight", (4, 64), "F8_E4M3", scope="engram_table"
        ),
        prefix
        + ".scale": WeightSpec(
            prefix + ".scale", (4, 2), "F8_E8M0", scope="engram_table"
        ),
        "linear.weight": WeightSpec("linear.weight", (64, 64), "F8_E4M3"),
    }
    config = SimpleNamespace(
        engram_layer_ids=[1], engram_num_embeddings=[4], engram_head_dim=64
    )
    with CheckpointReader(tmp_path, specs) as reader:
        assert reader.weight_map == indexed
        table = reader.engram_tables(config)[1]
        assert torch.equal(
            table.gather(np.array([[2]], dtype=np.int64))[0], values.float()[[2]]
        )
        (entry,) = (
            e for e in build_weight_manifest(specs) if e.source.name == "linear.weight"
        )
        assert torch.equal(
            reader.read(entry).view(torch.uint8),
            weights["linear.weight"].view(torch.uint8),
        )


@pytest.mark.parametrize("indexed", [True, False])
def test_checkpoint_reader_reads_each_shard_header_once(tmp_path, monkeypatch, indexed):
    """With or without the index, the map and the shape/dtype check share one
    read of each shard header."""
    weights = {f"w{i}.weight": torch.zeros(2, dtype=torch.bfloat16) for i in range(3)}
    _checkpoint(tmp_path, weights)
    if not indexed:
        (tmp_path / "model.safetensors.index.json").unlink()
    reads = []
    real = weight_utils.safetensors_header

    def counted(path):
        reads.append(os.path.basename(path))
        return real(path)

    monkeypatch.setattr(weight_utils, "safetensors_header", counted)
    specs = {name: WeightSpec(name, (2,), "BF16") for name in weights}
    with CheckpointReader(tmp_path, specs) as reader:
        assert set(reader.weight_map) == set(weights)
    assert sorted(reads) == [f"shard{i}.safetensors" for i in range(3)]


def test_shard_header_map_skips_metadata(tmp_path):
    """`save_file(..., metadata=...)` -- every torch-saved shard -- adds a
    `__metadata__` header entry. It names no tensor, so neither the map nor
    the headers carry it, and the reader does not see an unexpected tensor."""
    save_file(
        {"a.weight": torch.zeros(1)},
        tmp_path / "x.safetensors",
        metadata={"format": "pt"},
    )
    _, raw = weight_utils.safetensors_header(tmp_path / "x.safetensors")
    assert raw["__metadata__"] == {"format": "pt"}
    shards = weight_utils.SafetensorsShards(tmp_path)
    assert shards.index is None
    assert shards.weight_map == {"a.weight": "x.safetensors"}
    assert set(shards.headers["x.safetensors"]) == {"a.weight"}
    with CheckpointReader(tmp_path, {"a.weight": WeightSpec("a.weight", (1,), "F32")}):
        pass


@pytest.mark.parametrize("indexed", [True, False])
def test_unquantized_layer_keys_from_the_shared_shard_headers(tmp_path, indexed):
    """`unquantized_layer_keys` reads the same shards, index or not."""
    _checkpoint(
        tmp_path,
        {
            "model.layers.0.attn.wq.weight": torch.zeros(2, dtype=torch.bfloat16),
            "model.layers.1.attn.wq.weight": torch.zeros(2).to(torch.float8_e4m3fn),
            "model.layers.1.attn.wq.scale": torch.ones(1).to(torch.float8_e8m0fnu),
            "mtp.0.layers.2.ffn.w1.weight": torch.zeros(2, dtype=torch.float16),
        },
    )
    if not indexed:
        (tmp_path / "model.safetensors.index.json").unlink()
    weight_utils.unquantized_layer_keys.cache_clear()
    assert weight_utils.unquantized_layer_keys(str(tmp_path)) == {
        "layers.0.attn.wq",
        "layers.2.ffn.w1",
    }


def test_shard_header_map_refuses_duplicates_and_empty_directories(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors.index.json"):
        safetensors_weight_map(tmp_path)
    save_file({"a.weight": torch.zeros(1)}, tmp_path / "x.safetensors")
    save_file({"a.weight": torch.zeros(1)}, tmp_path / "y.safetensors")
    with pytest.raises(ValueError, match="stored in both"):
        safetensors_weight_map(tmp_path)


def _raw_shard(path, header_len, header_bytes=b""):
    path.write_bytes(header_len.to_bytes(8, "little") + header_bytes)
    return path


def test_safetensors_header_refuses_unreadable_shards(tmp_path):
    """An empty shard, a header length of 0 or past the limit, a truncated
    header and a non-object header are `ValueError`s naming the file, not a
    bare `struct.error`; `weight_iterator._read_header`, built on the same
    reader, still answers None for each so its caller falls back."""
    from atom.model_loader.weight_iterator import _read_header

    limit = weight_utils._MAX_SAFETENSORS_HEADER_BYTES
    (tmp_path / "empty.safetensors").write_bytes(b"")
    cases = {
        "empty.safetensors": "too short",
        _raw_shard(tmp_path / "zero.safetensors", 0).name: "outside",
        _raw_shard(tmp_path / "huge.safetensors", limit + 1).name: "outside",
        _raw_shard(tmp_path / "cut.safetensors", 64, b'{"a": ').name: "truncated",
        _raw_shard(tmp_path / "list.safetensors", 2, b"[]").name: "not a JSON object",
    }
    for name, message in cases.items():
        with pytest.raises(ValueError, match=message) as raised:
            weight_utils.safetensors_header(tmp_path / name)
        assert name in str(raised.value)
        assert _read_header(str(tmp_path / name)) is None, name
    save_file({"a.weight": torch.zeros(1)}, tmp_path / "ok.safetensors")
    header, offset = _read_header(str(tmp_path / "ok.safetensors"))
    assert set(header) == {"a.weight"}
    assert offset == 8 + weight_utils.safetensors_header(tmp_path / "ok.safetensors")[0]
    # Without an index, the map reads every shard: an empty one is refused.
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    save_file({"a.weight": torch.zeros(1)}, checkpoint / "a.safetensors")
    (checkpoint / "b.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="b.safetensors: 0 bytes, too short"):
        safetensors_weight_map(checkpoint)


def test_shard_index_takes_precedence_over_stray_shards(tmp_path, monkeypatch):
    """With an index, a `*.safetensors` file it does not name is not a shard:
    `weight_map` is the index and reads no header, and `headers` holds the
    indexed shards only."""
    _checkpoint(tmp_path, {f"w{i}.weight": torch.zeros(2) for i in range(2)})
    save_file({"stray.weight": torch.zeros(1)}, tmp_path / "stray.safetensors")
    reads = []
    real = weight_utils.safetensors_header

    def counted(path):
        reads.append(os.path.basename(path))
        return real(path)

    monkeypatch.setattr(weight_utils, "safetensors_header", counted)
    shards = weight_utils.SafetensorsShards(tmp_path)
    assert shards.weight_map == {
        "w0.weight": "shard0.safetensors",
        "w1.weight": "shard1.safetensors",
    }
    assert reads == []
    assert shards.shards == ("shard0.safetensors", "shard1.safetensors")
    assert set(shards.headers) == {"shard0.safetensors", "shard1.safetensors"}
    assert sorted(reads) == ["shard0.safetensors", "shard1.safetensors"]


def test_dspark_stage_count_without_shard_index(tmp_path):
    """The V4 DSpark draft's stage probe. Plain torch at import (see
    `test_dspark.py`), so the CPU job runs it."""
    from atom.models.deepseek_v4_dspark import _count_dspark_stages

    save_file(
        {f"mtp.{i}.attn.wo.weight": torch.zeros(1) for i in (0, 1, 2)},
        tmp_path / "model-00001-of-00001.safetensors",
        metadata={"format": "pt"},
    )
    assert _count_dspark_stages(str(tmp_path), default=0) == 3
    assert _count_dspark_stages(str(tmp_path / "absent"), default=5) == 5


def _dspark_hub_index(directory, stages):
    """A hub download of the index alone: `stages` DSpark stages, no shard."""
    directory.mkdir()
    index = directory / "model.safetensors.index.json"
    weight_map = {f"mtp.{i}.attn.wo.weight": "model.safetensors" for i in stages}
    index.write_text(json.dumps({"weight_map": weight_map}))
    return index


def _hub_failure(kind, tmp_path):
    """`hf_hub_download` failing the way huggingface_hub 2.4.0 does, or
    returning an index that is not a usable `weight_map`."""
    from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

    raised = {
        "offline": LocalEntryNotFoundError("offline: no cached index"),
        "invalid_id": HFValidationError("invalid repo id"),
    }
    if kind in raised:

        def download(repo_id, filename):
            raise raised[kind]

        return download
    content = {"bad_json": "{", "no_weight_map": "{}", "not_object": "[]"}[kind]
    (tmp_path / "hub").mkdir()
    index = tmp_path / "hub" / "model.safetensors.index.json"
    index.write_text(content)
    return lambda repo_id, filename: str(index)


@pytest.mark.parametrize(
    "kind", ["offline", "invalid_id", "bad_json", "no_weight_map", "not_object"]
)
def test_dspark_stage_count_hub_id_falls_back_to_snapshot_shards(
    tmp_path, monkeypatch, kind
):
    """A hub id whose index cannot be had (offline, an invalid id, or an
    index that is not JSON, has no ``weight_map`` or is not an object) is
    counted from the shard headers of its local snapshot, which has no index."""
    import huggingface_hub

    from atom.models.deepseek_v4_dspark import _count_dspark_stages

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    save_file(
        {f"mtp.{i}.attn.wo.weight": torch.zeros(1) for i in (0, 1, 2)},
        snapshot / "model-00001-of-00001.safetensors",
        metadata={"format": "pt"},
    )
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", _hub_failure(kind, tmp_path)
    )
    resolved = []

    def snapshot_download(repo_id, **kwargs):
        resolved.append(repo_id)
        return str(snapshot)

    monkeypatch.setattr(weight_utils, "snapshot_download", snapshot_download)
    assert _count_dspark_stages("org/dspark", default=0) == 3
    assert resolved == ["org/dspark"]


def test_dspark_stage_count_hub_id_reads_the_downloaded_index(tmp_path, monkeypatch):
    """A hub id is counted from its index, the one file downloaded; no shard
    header is read and the local snapshot is not consulted."""
    import huggingface_hub

    from atom.models.deepseek_v4_dspark import _count_dspark_stages

    index = _dspark_hub_index(tmp_path / "hub", (0, 1))
    downloads = []

    def hf_hub_download(repo_id, filename):
        downloads.append((repo_id, filename))
        return str(index)

    def unexpected(*args, **kwargs):
        raise AssertionError("the index alone answers")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(weight_utils, "snapshot_download", unexpected)
    monkeypatch.setattr(weight_utils, "safetensors_header", unexpected)
    assert _count_dspark_stages("org/dspark", default=0) == 2
    assert downloads == [("org/dspark", "model.safetensors.index.json")]


@pytest.mark.parametrize(
    "stored, bf16",
    [
        ({"weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, True),
        (
            {
                "weight": torch.zeros(2, 2).to(torch.float8_e4m3fn),
                "scale": torch.ones(1, 1).to(torch.float8_e8m0fnu),
            },
            False,
        ),
    ],
)
def test_v4_wo_a_probe_without_shard_index(tmp_path, stored, bf16):
    """V4's (target and DSpark draft) wo_a probe picks BF16 vs FP8+scale
    parameters. Without the index it reads the shard headers: answering
    "not BF16" for a BF16 `wo_a` would build FP8+scale params over it."""
    from aiter_stub import atom_without_aiter

    save_file(
        {f"layers.0.attn.wo_a.{leaf}": t for leaf, t in stored.items()},
        tmp_path / "model-00001-of-00001.safetensors",
        metadata={"format": "pt"},
    )
    with atom_without_aiter() as import_module:
        deepseek_v4 = import_module("atom.models.deepseek_v4")
        assert deepseek_v4._wo_a_is_bf16_on_disk(str(tmp_path)) is bf16


def _mapping_perms(tensor):
    """Permissions of the mapping `tensor` lies in (`/proc/self/maps`)."""
    address = tensor.data_ptr()
    with open("/proc/self/maps") as maps:
        for line in maps:
            span, perms = line.split()[:2]
            lo, hi = (int(x, 16) for x in span.split("-"))
            if lo <= address < hi:
                return perms
    return None


def test_engram_provider_maps_independent_shards_and_only_gathers_rows(tmp_path):
    prefix = "layers.1.engram.embed"
    values = (
        torch.arange(256, dtype=torch.float32).reshape(4, 64).to(torch.float8_e4m3fn)
    )
    scales = torch.tensor([[1.0, 2.0], [0.25, 4.0], [2.0, 0.5], [0.25, 0.125]]).to(
        torch.float8_e8m0fnu
    )
    _checkpoint(tmp_path, {prefix + ".weight": values, prefix + ".scale": scales})
    specs = {
        prefix
        + ".weight": WeightSpec(
            prefix + ".weight", (4, 64), "F8_E4M3", scope="engram_table"
        ),
        prefix
        + ".scale": WeightSpec(
            prefix + ".scale", (4, 2), "F8_E8M0", scope="engram_table"
        ),
    }
    config = SimpleNamespace(
        engram_layer_ids=[1], engram_num_embeddings=[4], engram_head_dim=64
    )
    with CheckpointReader(tmp_path, specs) as reader:
        table = reader.engram_tables(config)[1]
        actual = table.gather(np.array([[3, 0]], dtype=np.int64))
        expected = values.float()[[3, 0]] * scales.float()[[3, 0]].repeat_interleave(
            32, 1
        )
        assert torch.equal(actual[0], expected)
        assert table._tensor.device.type == "cpu" and table.dtype == torch.float8_e4m3fn
        # Shared read-only mappings, not safe_open handles (`shared_tensor`).
        assert not reader._handles
        assert _mapping_perms(table._tensor) == "r--s"
        assert _mapping_perms(table._scale) == "r--s"
        with pytest.raises(ValueError, match="owned by host"):
            reader.read(build_weight_manifest(specs)[0])


def test_real_engram_native_rows(schema):
    directory = os.environ.get("ATOM_DSV41_REFERENCE")
    if not directory:
        pytest.skip("Set ATOM_DSV41_REFERENCE for real Engram table probes")
    config = get_hf_config(directory)
    with CheckpointReader(directory, schema) as reader:
        tables = reader.engram_tables(config)
        for layer, table in tables.items():
            indices = np.array([0, 101, table.num_rows - 1], dtype=np.int64)
            actual = table.gather(indices)
            expected = []
            for row in indices:
                data = table._tensor[int(row) : int(row) + 1].float()
                scale = table._scale[int(row) : int(row) + 1].float()
                expected.append(
                    (data.reshape(1, 8, 32) * scale[:, :, None]).reshape(256)
                )
            assert torch.equal(actual, torch.stack(expected)), layer
            assert table._tensor.device.type == "cpu"


def test_packed_rules_claim_exactly_their_own_checkpoint_tensors(schema):
    """Every fusion rule is a substring match, so state which names it takes.

    `attn.wkv` and `attn.compressor.wkv` differ only in what sits between
    `attn.` and `.wkv`, and `attn.wq_a` differs from `attn.wq_b` in one
    character. The loader takes the first rule whose key is a substring and
    stops looking, so a rule that reaches one tensor too far does not fail --
    it loads that tensor into the wrong half of a fused parameter.
    """
    require_gpu_stack("aiter", reason="the model module builds AITER-backed layers")
    from atom.models.deepseek_v41.model import DeepseekV41ForCausalLM

    rules = DeepseekV41ForCausalLM.packed_modules_mapping
    claims = {key: {name for name in schema if key in name} for key in rules}
    for left, right in itertools.combinations(rules, 2):
        assert not claims[left] & claims[right], (left, right)
    for key, names in claims.items():
        assert names, key
        # The key must land on a whole module path, not inside one: every name
        # it claims has to end with the key plus one tensor suffix.
        for name in names:
            assert name.rsplit(".", 1)[0].endswith(key), (key, name)
    # `layers.{i}.attn.wq_a` and `attn.wkv` for the 40 backbone layers and the
    # 3 draft stages, weight and scale each.
    assert len(claims["attn.wq_a"]) == len(claims["attn.wkv"]) == 86
    # The two near misses, named rather than left to a set that came out empty:
    # the compressor's own BF16 `wkv` (no scale), and the query's second half.
    assert "layers.2.attn.compressor.wkv.weight" in schema
    assert "layers.2.attn.compressor.wkv.weight" not in claims["attn.wkv"]
    assert "layers.2.attn.wq_b.weight" in schema
    assert "layers.2.attn.wq_b.weight" not in claims["attn.wq_a"]


def test_converted_draft_schema_follows_the_checkpoint():
    """A checkpoint that converted the draft's linears too (`fp4ptpc_draft`) has
    them per-channel; everything else, `wo_a` and the backbone included, is as
    the published conversion."""
    config = fp4ptpc_config()
    assert config.fp4ptpc_draft is False
    published = checkpoint_schema(config)
    config.fp4ptpc_draft = True
    converted = checkpoint_schema(config)
    assert len(converted) == len(published)
    draft_linears = (
        "mtp.0.attn.wq_a",
        "mtp.0.attn.wkv",
        "mtp.0.attn.wq_b",
        "mtp.0.attn.wo_b",
        "mtp.0.ffn.shared_experts.w1",
        "mtp.0.ffn.shared_experts.w2",
        "mtp.0.main_proj",
    )
    for name in draft_linears:
        weight, scale = converted[name + ".weight"], converted[name + ".weight_scale"]
        assert weight.dtype == "F8_E4M3" and weight.block is None
        assert scale.dtype == "F32" and scale.shape == (weight.shape[0], 1)
        assert name + ".scale" not in converted
        assert published[name + ".scale"].dtype == "F8_E8M0"
    assert converted["mtp.0.attn.wo_a.scale"].dtype == "F8_E8M0"
    assert all(
        converted[name] == spec
        for name, spec in published.items()
        if not name.startswith("mtp.")
    )
    # A native checkpoint ignores the field.
    native = get_hf_config(str(FIXTURES))
    native.fp4ptpc_draft = True
    assert checkpoint_schema(native) == checkpoint_schema(get_hf_config(str(FIXTURES)))


def test_draft_linears_converted_reads_the_checkpoint(tmp_path):
    native = tmp_path / "native"
    converted = tmp_path / "converted"
    for directory, scale in ((native, "scale"), (converted, "weight_scale")):
        directory.mkdir()
        _checkpoint(
            directory,
            {
                "layers.0.attn.wkv.weight_scale": torch.ones(512, 1),
                f"mtp.0.attn.wkv.{scale}": torch.ones(512, 1),
            },
        )
    assert not draft_linears_converted(native)
    assert draft_linears_converted(converted)
    assert not draft_linears_converted(tmp_path / "not-a-directory")
    # `get_hf_config` records it on an FP4PTPC checkpoint's text config.
    raw = json.loads((FIXTURES / "config.json").read_text())
    for directory in (native, converted):
        (directory / "config.json").write_text(
            json.dumps({**raw, "quantization_config": FP4PTPC_QUANTIZATION})
        )
    assert get_hf_config(str(native)).fp4ptpc_draft is False
    assert get_hf_config(str(converted)).fp4ptpc_draft is True


def test_draft_linears_converted_resolves_a_hub_id(tmp_path, monkeypatch):
    """A hub id reads its snapshot in the hub cache; one not downloaded yet
    reads as not converted, as `unquantized_layer_keys` does."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _checkpoint(snapshot, {"mtp.0.attn.wkv.weight_scale": torch.ones(512, 1)})
    resolved = []

    def snapshot_download(repo_id, **kwargs):
        resolved.append((repo_id, kwargs.get("local_files_only")))
        return str(snapshot)

    monkeypatch.setattr(weight_utils, "snapshot_download", snapshot_download)
    assert draft_linears_converted("org/converted")
    assert resolved == [("org/converted", True)]

    def not_downloaded(repo_id, **kwargs):
        raise FileNotFoundError(repo_id)

    monkeypatch.setattr(weight_utils, "snapshot_download", not_downloaded)
    assert not draft_linears_converted("org/converted")


@pytest.mark.parametrize("fused", [True, False])
def test_draft_expert_mapping_covers_a_fused_shared_expert(fused):
    require_gpu_stack("aiter", reason="the draft module builds AITER-backed layers")
    from atom.models.deepseek_v41.dspark import DeepseekV41DSpark

    draft = SimpleNamespace(
        config=SimpleNamespace(dspark_n_routed_experts=128, n_shared_experts=1),
        disable_fused_shared_loading=not fused,
    )
    mapping = DeepseekV41DSpark.get_expert_mapping(draft)
    expert_ids = {expert_id for _, _, expert_id, _ in mapping}
    assert expert_ids == set(range(129 if fused else 128))
