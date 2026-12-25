# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A rollout sleep frees DeepSeek-V4.1's KV pools, which its attention
builder allocates itself rather than in the runner's paged buffer."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def backend():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.deepseek_v41.backend")


def _builder(backend, staging):
    builder = object.__new__(backend.DeepseekV41MetadataBuilder)
    builder.cache, builder.copies = object(), object()
    builder.engram = SimpleNamespace(host=SimpleNamespace(overlap=staging))
    return builder


def test_release_drops_the_pools_and_the_last_engram_step(backend):
    """The step views the STATE cursor: kept, it held the 60 GiB arena of a
    TP4 sliceB rollout through every sleep."""
    staging = SimpleNamespace(step=object())
    builder = _builder(backend, staging)
    assert builder.holds_kv_pools()

    builder.release_kv_pools()

    assert not builder.holds_kv_pools()
    assert builder.copies is None and staging.step is None


def test_release_without_engram_overlap(backend):
    builder = _builder(backend, None)
    builder.release_kv_pools()
    assert not builder.holds_kv_pools()
