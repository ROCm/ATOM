# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reading hidden states back out of Mooncake, against an in-memory store."""

from __future__ import annotations

import ctypes
import logging

import pytest
import torch
from atomrl.transfer import eagle_mooncake_store
from atomrl.transfer.eagle_mooncake_store import EagleMooncakeStore
from atomrl.transfer.mooncake_config import MooncakeConfig

HIDDEN = 4


class _Buffer:
    """What Mooncake's ``batch_get_buffer`` returns for one key."""

    def __init__(self, tensor: torch.Tensor):
        self._bytes = tensor.contiguous().view(torch.uint8).flatten().tolist()
        self._memory = (ctypes.c_ubyte * len(self._bytes))(*self._bytes)

    def ptr(self) -> int:
        return ctypes.addressof(self._memory)

    def size(self) -> int:
        return len(self._bytes)


class _UnsizedBuffer(_Buffer):
    size = None


class _SizeAttributeBuffer(_Buffer):
    """A handle that exposes its size as a number rather than a method."""

    def __init__(self, tensor: torch.Tensor):
        super().__init__(tensor)
        self.size = len(self._bytes)


class _Objects:
    def __init__(self, objects: dict[str, _Buffer]):
        self._objects = objects

    def batch_get_buffer(self, keys):
        return [self._objects[key] for key in keys]


def _row(length: int) -> dict[str, torch.Tensor]:
    return {
        "hs": torch.arange(length * HIDDEN, dtype=torch.float32)
        .reshape(length, HIDDEN)
        .to(torch.bfloat16),
        "ids": torch.arange(1, length + 1, dtype=torch.int64),
        "lhs": torch.arange(length * HIDDEN, dtype=torch.float32)
        .reshape(length, HIDDEN)
        .neg()
        .to(torch.bfloat16),
    }


def _store(
    stored_length: int, *, verify: bool, buffer=_Buffer, lengths: dict | None = None
) -> EagleMooncakeStore:
    """A store holding one row; ``lengths`` overrides single objects' lengths."""
    lengths = lengths or {}
    store = EagleMooncakeStore(MooncakeConfig())
    store._store = _Objects(
        {
            f"row_{name}": buffer(_row(lengths.get(name, stored_length))[name])
            for name in ("hs", "ids", "lhs")
        }
    )
    # Mark it set up: there is no Mooncake to connect to here.
    store._initialized = True
    store._init_event.set()
    store.verify_object_sizes = verify
    return store


def _get(store: EagleMooncakeStore, length: int):
    return store.get(
        "row",
        {
            "hidden_states": (length, HIDDEN),
            "input_ids": (length,),
            "last_hidden_states": (length, HIDDEN),
        },
        {"hidden_states": torch.bfloat16},
        torch.device("cpu"),
    )


def test_a_row_of_the_expected_size_is_returned():
    output = _get(_store(5, verify=True), 5)

    assert torch.equal(output.hidden_states, _row(5)["hs"])
    assert torch.equal(output.input_ids, _row(5)["ids"])
    assert torch.equal(output.last_hidden_states, _row(5)["lhs"])


@pytest.mark.parametrize(
    ("name", "bytes_per_position"),
    [("hs", HIDDEN * 2), ("ids", 8), ("lhs", HIDDEN * 2)],
)
def test_each_object_of_a_row_is_checked_under_its_own_key(name, bytes_per_position):
    store = _store(5, verify=True, lengths={name: 4})

    with pytest.raises(RuntimeError, match=f"row_{name} ") as excinfo:
        _get(store, 5)

    message = str(excinfo.value)
    assert f"{4 * bytes_per_position} bytes" in message
    assert f"{5 * bytes_per_position} bytes" in message


def test_a_size_given_as_a_number_is_checked_too():
    with pytest.raises(RuntimeError, match="row_hs "):
        _get(_store(3, verify=True, buffer=_SizeAttributeBuffer), 5)

    output = _get(_store(5, verify=True, buffer=_SizeAttributeBuffer), 5)
    assert torch.equal(output.input_ids, _row(5)["ids"])


@pytest.mark.parametrize("stored_length", [3, 7], ids=["shorter", "longer"])
def test_a_row_of_another_size_is_refused_when_sizes_are_verified(stored_length):
    """A teacher that wrote fewer positions than the row has must not train."""
    store = _store(stored_length, verify=True)

    with pytest.raises(RuntimeError, match="row_hs") as excinfo:
        _get(store, 5)

    message = str(excinfo.value)
    assert f"{stored_length * HIDDEN * 2} bytes" in message
    assert f"{5 * HIDDEN * 2} bytes" in message


def test_sizes_are_not_verified_unless_asked():
    """Readers that predate the check keep reading the bytes they ask for."""
    store = EagleMooncakeStore(MooncakeConfig())
    assert store.verify_object_sizes is False

    output = _get(_store(7, verify=False), 5)

    assert torch.equal(output.hidden_states, _row(7)["hs"][:5])
    assert torch.equal(output.input_ids, _row(7)["ids"][:5])


def test_a_mooncake_build_without_object_sizes_is_reported_once(caplog, monkeypatch):
    monkeypatch.setattr(eagle_mooncake_store, "_warned_unsized_objects", False)
    store = _store(5, verify=True, buffer=_UnsizedBuffer)

    with caplog.at_level(logging.WARNING, logger=eagle_mooncake_store.logger.name):
        first = _get(store, 5)
        _get(store, 5)

    assert torch.equal(first.input_ids, _row(5)["ids"])
    warnings = [r for r in caplog.records if "object sizes" in r.getMessage()]
    assert len(warnings) == 1
