# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``WeightSink``: the constructor's ``verify`` is the default of ``sync``; a staged
checkpoint plan needs the cross-node reader."""

from types import SimpleNamespace

import pytest
from atomrl.mori_pull.api import WeightSink


class _Side:
    def __init__(self):
        self.loaded = []

    def write_targets(self):
        return []

    def placement(self):
        return SimpleNamespace(global_rank=0)

    def finalize(self, names):
        pass

    def begin_checkpoint_load(self):
        pass

    def end_checkpoint_load(self):
        pass

    def load_checkpoint(self, batch):
        self.loaded.append(batch)


class _Reader:
    def __init__(self):
        self.verify = None

    def sync(self, load=None, verify=False):
        self.verify = verify
        return {}


def _staged_sink(verify):
    sink = WeightSink(
        _Side(),
        [],
        plan=SimpleNamespace(meta={"staged_checkpoint": {"w": {}}}),
        verify=verify,
    )
    sink._reader = _Reader()
    return sink


def test_sync_uses_the_constructors_verify_by_default():
    sink = _staged_sink(True)
    sink.sync(1)
    assert sink._reader.verify is True


def test_sync_argument_overrides_the_constructors_verify():
    sink = _staged_sink(True)
    sink.sync(1, verify=False)
    assert sink._reader.verify is False


def test_staged_checkpoint_plan_is_refused_on_the_same_node_reader():
    sink = WeightSink(
        _Side(), [], plan=SimpleNamespace(meta={"staged_checkpoint": {"w": {}}})
    )
    with pytest.raises(NotImplementedError, match="cross-node"):
        sink.prepare()
