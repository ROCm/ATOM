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
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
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
