# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A checkpoint directory whose listing fails is not an empty checkpoint.

On a network mount a listing can fail in one process while its neighbours'
succeed (seen: EIO in one of four processes listing one NFS directory at
once). `glob.glob` and `Path.glob` answer such a listing with no file, so the
rank it happens to reads no shard, loads nothing and raises nothing; for a
drafter's checkpoint the server then rejects every draft for as long as it
runs. The readers below list through `weight_utils.safetensors_file_names`,
which raises.
"""

import contextlib
import errno
import os
from pathlib import Path
from unittest import mock

import pytest
import torch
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


def test_the_loader_reads_the_shards_and_no_hidden_file(checkpoint):
    """What `glob("*.safetensors")` gave the loader: a copy made on macOS
    leaves an AppleDouble ``._<shard>`` beside each shard."""
    hidden = "._" + SHARDS[0]
    for other in (hidden, "config.json", "model.safetensors.index.json.bak"):
        (Path(checkpoint) / other).write_bytes(b"")
    names = weight_utils.safetensors_file_names(checkpoint)
    assert sorted(names) == [hidden, *SHARDS]
    files = weight_iterator._weight_files(checkpoint)
    assert sorted(files) == [os.path.join(checkpoint, shard) for shard in SHARDS]
