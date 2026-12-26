# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A checkpoint directory whose listing fails is not an empty checkpoint.

On a network mount a listing can fail in one process while its neighbours'
succeed (seen: EIO in one of four processes listing one NFS directory at
once). `glob.glob` and `Path.glob` answer such a listing with no file, so the
rank it happens to reads no shard, loads nothing and raises nothing; for a
drafter's checkpoint the server then rejects every draft for as long as it
runs. A checkpoint with an index is not listed at all: its index names its
shards. One without is listed through `weight_utils.safetensors_file_names`,
which raises, and the probes that ask a checkpoint one question before the
model is built (which dtype, how many stages) pass that error on rather than
answer "no": the rank it happens to would build other parameters than its
peers.
"""

import contextlib
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter
from safetensors.torch import save_file

from atom.model_loader import weight_iterator, weight_utils

SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


@pytest.fixture
def checkpoint(tmp_path) -> str:
    """Two shards and no index: every reader below has to list the directory."""
    for number, shard in enumerate(SHARDS):
        save_file({f"layers.{number}.weight": torch.zeros(2)}, tmp_path / shard)
    return str(tmp_path)


@contextlib.contextmanager
def listing_fails(directory: str, num_entries_read: int | None):
    """`os.scandir(directory)` fails with EIO: where the directory is opened
    (`num_entries_read` None), else on the read after that many entries."""
    scandir = os.scandir

    def io_error() -> OSError:
        return OSError(errno.EIO, os.strerror(errno.EIO), directory)

    class FailingListing:
        def __init__(self):
            self.entries = scandir(directory)
            self.num_read = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            self.close()

        def close(self):
            self.entries.close()

        def __iter__(self):
            return self

        def __next__(self):
            if self.num_read == num_entries_read:
                raise io_error()
            self.num_read += 1
            return next(self.entries)

    def failing_scandir(path="."):
        if os.fspath(path) != directory:
            return scandir(path)
        if num_entries_read is None:
            raise io_error()
        return FailingListing()

    with mock.patch.object(os, "scandir", failing_scandir):
        yield


@contextlib.contextmanager
def read_fails(path: str):
    """Opening the file `path` fails with EIO."""
    builtin_open = open

    def failing_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == path:
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return builtin_open(file, *args, **kwargs)

    with mock.patch("builtins.open", failing_open):
        yield


def write_index(directory: Path, weight_map: dict[str, str]) -> None:
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )


READERS = {
    # The generic loader's: a whole load, a load in passes, the weight cache.
    "load": lambda directory: list(
        weight_iterator.safetensors_weights_iterator(directory)
    ),
    "load in passes": weight_iterator.indexed_weights_iterator,
    "tensor table": weight_iterator.tensor_table,
    # `SafetensorsShards`', which lists where the checkpoint has no index.
    "weight map": weight_utils.safetensors_weight_map,
    "unquantized layers": weight_utils.unquantized_layer_keys,
}


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
@pytest.mark.parametrize("num_entries_read", [None, 0, 1])
def test_a_listing_that_fails_raises(checkpoint, reader, num_entries_read):
    with (
        listing_fails(checkpoint, num_entries_read),
        pytest.raises(OSError) as raised,
    ):
        reader(checkpoint)
    # The listing's own error, not "this checkpoint has no shard".
    assert raised.value.errno == errno.EIO


def test_a_checkpoint_with_an_index_is_not_listed(checkpoint):
    """The index names the shards, so no reader depends on a listing: each
    answers a directory that cannot be listed as it answers one that can.
    A ``*.safetensors`` file the index does not name is none of its shards."""
    directory = Path(checkpoint)
    weight_map = {
        f"layers.{number}.weight": shard for number, shard in enumerate(SHARDS)
    }
    write_index(directory, weight_map)
    save_file({"layers.0.weight": torch.ones(2)}, directory / "model.safetensors")
    shards = [os.path.join(checkpoint, shard) for shard in SHARDS]
    with listing_fails(checkpoint, None):
        assert weight_iterator._weight_files(checkpoint) == shards
        loaded = dict(weight_iterator.safetensors_weights_iterator(checkpoint))
        in_passes = weight_iterator.indexed_weights_iterator(checkpoint)
        table = weight_iterator.tensor_table(checkpoint)
        assert weight_utils.safetensors_weight_map(checkpoint) == weight_map
    assert sorted(loaded) == sorted(weight_map)
    assert not loaded["layers.0.weight"].any()  # the indexed shard's, not the copy's
    assert sorted(name for name, _ in in_passes(checkpoint, False, None)) == sorted(
        weight_map
    )
    assert sorted(table) == sorted(weight_map)


def _has_tensor_suffix(directory):
    from atom.models.utils import ckpt_has_tensor_suffix

    return ckpt_has_tensor_suffix(directory, "weight_scale")


def _shared_expert_count(directory):
    from atom.models.utils import ckpt_shared_expert_count

    return ckpt_shared_expert_count(directory)


def _v4_routed_expert_dtype(directory):
    from atom.models.deepseek_v4_expert_dtype import probe_v4_routed_expert_dtype

    return probe_v4_routed_expert_dtype(directory)


def _dspark_stage_count(directory):
    from atom.models.deepseek_v4_dspark import _count_dspark_stages

    return _count_dspark_stages(directory, default=0)


def _v4_wo_a_is_bf16(directory):
    with atom_without_aiter() as load:
        return load("atom.models.deepseek_v4")._wo_a_is_bf16_on_disk(directory)


def _qwen4_exp_mtp_weights_quantized(directory):
    with atom_without_aiter() as load:
        return load("atom.models.qwen4_exp_mtp")._mtp_weights_quantized(directory)


# Each with the answer it gives the fixture's checkpoint, which holds none of
# the tensors it looks for.
PROBES = {
    "tensor suffix": (_has_tensor_suffix, False),
    "shared expert count": (_shared_expert_count, 0),
    "V4 routed expert dtype": (_v4_routed_expert_dtype, None),
    "DSpark stage count": (_dspark_stage_count, 0),
    "V4 wo_a dtype": (_v4_wo_a_is_bf16, False),
    "Qwen4Exp MTP quantized": (_qwen4_exp_mtp_weights_quantized, True),
}


@pytest.mark.parametrize("probe, answer", PROBES.values(), ids=PROBES.keys())
@pytest.mark.parametrize("num_entries_read", [None, 0, 1])
def test_a_probe_does_not_answer_a_listing_that_fails(
    checkpoint, probe, answer, num_entries_read
):
    assert probe(checkpoint) == answer
    with (
        listing_fails(checkpoint, num_entries_read),
        pytest.raises(OSError) as raised,
    ):
        probe(checkpoint)
    assert raised.value.errno == errno.EIO


@pytest.mark.parametrize("probe, answer", PROBES.values(), ids=PROBES.keys())
def test_a_probe_answers_a_directory_without_a_checkpoint(tmp_path, probe, answer):
    """A directory that holds neither an index nor a shard (a model's config
    alone, under ``--load_dummy``) is no checkpoint, and no error."""
    assert probe(str(tmp_path)) == answer


# The two probes that go on from the weight map to the header of a tensor's
# shard, each with a tensor it looks for, its answer for it, and its answer
# where there is no checkpoint.
SHARD_PROBES = {
    "V4 routed expert dtype": (
        _v4_routed_expert_dtype,
        {"layers.0.ffn.experts.0.w1.weight": torch.zeros(2, 2, dtype=torch.uint8)},
        "fp4",
        None,
    ),
    "V4 wo_a dtype": (
        _v4_wo_a_is_bf16,
        {"layers.0.attn.wo_a.weight": torch.zeros(2, 2, dtype=torch.bfloat16)},
        True,
        False,
    ),
}


@pytest.mark.parametrize(
    "probe, stored, answer, no_checkpoint",
    SHARD_PROBES.values(),
    ids=SHARD_PROBES.keys(),
)
def test_a_probe_does_not_answer_a_shard_that_fails_to_read(
    tmp_path, probe, stored, answer, no_checkpoint
):
    """With an index the weight map reads no shard, so the header of the
    tensor's shard is the probe's first read of one: a shard that is absent is
    no checkpoint, one that fails to read is the caller's error."""
    write_index(tmp_path, dict.fromkeys(stored, SHARDS[0]))
    assert probe(str(tmp_path)) == no_checkpoint
    shard = tmp_path / SHARDS[0]
    save_file(stored, shard)
    assert probe(str(tmp_path)) == answer
    with read_fails(str(shard)), pytest.raises(OSError) as raised:
        probe(str(tmp_path))
    assert raised.value.errno == errno.EIO


@pytest.mark.parametrize("num_entries_read", [None, 0, 1])
def test_an_encoder_directory_that_cannot_be_listed_raises(tmp_path, num_entries_read):
    """`<model>/encoding/` holds the model's own message encoder: taking a
    failed listing for a model without one renders every prompt with the
    Jinja template instead."""
    from atom.entrypoints.openai.chat_encoders import _load_encoder_from_dir

    encoding = tmp_path / "encoding"
    encoding.mkdir()
    (encoding / "encoding_dsv4.py").write_text(
        "def encode_messages(messages, **kwargs):\n    return ''\n"
    )
    assert _load_encoder_from_dir(str(tmp_path)).name == "encoding_dsv4"
    with (
        listing_fails(str(encoding), num_entries_read),
        pytest.raises(OSError) as raised,
    ):
        _load_encoder_from_dir(str(tmp_path))
    assert raised.value.errno == errno.EIO


def test_an_encoder_config_that_cannot_be_read_raises(tmp_path):
    """The generic ``encoding/encoding.py`` is prepared for the model type its
    ``config.json`` names: taking a failed read for a model without one
    prepares every request by the default rules instead."""
    from atom.entrypoints.openai.chat_encoders import _load_encoder_from_dir

    encoding = tmp_path / "encoding"
    encoding.mkdir()
    (encoding / "encoding.py").write_text(
        "def encode_messages(messages, **kwargs):\n    return ''\n"
    )
    assert _load_encoder_from_dir(str(tmp_path)).name == "encoding"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "deepseek_v41"}))
    assert _load_encoder_from_dir(str(tmp_path)).name == "encoding_dsv41"
    with read_fails(str(config)), pytest.raises(OSError) as raised:
        _load_encoder_from_dir(str(tmp_path))
    assert raised.value.errno == errno.EIO


def _dummy_load(directory: str, weights_iterator=None) -> set[str]:
    """The parameters a ``--load_dummy`` load of `directory` wrote, read
    through `weights_iterator` where one is given."""
    hf_config = SimpleNamespace(num_hidden_layers=1)
    with atom_without_aiter() as load, contextlib.ExitStack() as patches:
        loader = load("atom.model_loader.loader")
        if weights_iterator is not None:
            patches.enter_context(
                mock.patch.object(
                    loader, "safetensors_weights_iterator", weights_iterator
                )
            )
        return loader.load_model(
            torch.nn.Module(), directory, hf_config, load_dummy="empty"
        )


def test_a_dummy_load_needs_no_shard(tmp_path):
    """``--load_dummy`` reads no checkpoint: a directory that holds an index
    and none of the shards it names (a drafter's, fetched without its weights)
    loads, as it did when the loader listed the directory."""
    write_index(tmp_path, {"weight": SHARDS[0]})
    assert _dummy_load(str(tmp_path)) == set()


def test_a_dummy_load_does_not_ask_for_the_weights(tmp_path):
    """Nor are the weights asked for at all: no header is read, and a hub id
    is not downloaded for a load that keeps none of it."""
    asked = mock.Mock(return_value=iter(()))
    assert _dummy_load(str(tmp_path), weights_iterator=asked) == set()
    asked.assert_not_called()


def test_a_hidden_file_is_no_shard(checkpoint):
    """A copy made on macOS leaves an AppleDouble ``._<shard>`` beside each
    shard: no safetensors file, and no reader takes it for one."""
    for other in ("._" + SHARDS[0], "config.json", "model.safetensors.index.json.bak"):
        (Path(checkpoint) / other).write_bytes(b"")
    assert sorted(weight_utils.safetensors_file_names(checkpoint)) == list(SHARDS)
    files = weight_iterator._weight_files(checkpoint)
    assert sorted(files) == [os.path.join(checkpoint, shard) for shard in SHARDS]
    assert set(weight_utils.safetensors_weight_map(checkpoint).values()) == set(SHARDS)
    assert weight_utils.unquantized_layer_keys(checkpoint) == {"layers.0", "layers.1"}


def test_a_directory_named_like_a_pattern_is_listed(tmp_path):
    """`glob(os.path.join(directory, "*.safetensors"))` read the brackets of
    ``model[v1]`` as a character class and listed no shard."""
    directory = tmp_path / "model[v1]"
    directory.mkdir()
    save_file({"layers.0.weight": torch.zeros(2)}, directory / SHARDS[0])
    assert weight_iterator._weight_files(str(directory)) == [
        os.path.join(str(directory), SHARDS[0])
    ]
    names = [
        name for name, _ in weight_iterator.safetensors_weights_iterator(str(directory))
    ]
    assert names == ["layers.0.weight"]
