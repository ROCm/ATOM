# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""When the sparse MLA builder pins an FP4 prefill logits plane, how big it is,
and that the FP4 prefill bands against it.

`_fp4_prefill_plane_capacity` sizes, and `_fp4_prefill_plane` decides at init
whether every builder allocates, a second logits plane (up to the logits budget
per GPU, counted against the KV pool) for the FP4 prefill to band its rows
against; `_prefill_fp4_rows` decides which plane those rows are banded against.
A wrong answer is silent: an FP8-index deployment, or one whose decode plane
already holds a step's rows (a large max_num_seqs), would lose that memory for
nothing, and an FP4 one with a small decode plane would fall back to bands
sized by it. These pin all three.

The methods run unbound on stubs carrying only the attributes they read, so the
code under test is the shipped code. `aiter_mla` is loaded against AITER's
stand-ins on a host without a GPU (the CPU job), and with the real AITER on a
GPU host.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    chunk = load("atom.model_ops.sparse_indexer_chunk")

Builder = aiter_mla.AiterMLAMetadataBuilder

# Not a multiple of the plane's 64-column row alignment, so a plane sized at
# the aligned width instead of the raw model length would show.
MAX_MODEL_LEN = (1 << 20) + 3
MAX_TOKENS = 16384


def _builder(*, fp4=True, kpool=1, dcp=1):
    return SimpleNamespace(
        _indexer_fp4=fp4,
        index_kpool=kpool,
        dcp_world_size=dcp,
        max_num_batched_tokens=MAX_TOKENS,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(max_model_len=MAX_MODEL_LEN)
        ),
    )


@pytest.fixture
def pcp(monkeypatch):
    def set_world(n):
        monkeypatch.setattr(aiter_mla, "get_pcp_world_size", lambda: n)

    set_world(1)
    return set_world


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"fp4": False}, id="fp8-index"),
        pytest.param({"kpool": 4}, id="pooled-indexer"),
        pytest.param({"dcp": 2}, id="dcp"),
    ],
)
def test_no_plane_outside_fp4_plain_tp(pcp, kwargs):
    assert Builder._fp4_prefill_plane_capacity(_builder(**kwargs)) == 0


@pytest.mark.parametrize("pcp_world", [1, 2])
def test_fp4_plane_holds_a_steps_rows_at_the_raw_model_length(pcp, pcp_world):
    pcp(pcp_world)
    rows = -(-MAX_TOKENS // pcp_world)
    got = Builder._fp4_prefill_plane_capacity(_builder())
    # A step's rows (a PCP rank's), as many as the logits budget allows, each
    # the raw model length wide.
    assert got == chunk.logits_rows(rows, MAX_MODEL_LEN) * MAX_MODEL_LEN
    assert got % MAX_MODEL_LEN == 0 and got > 0


def test_fp4_prefill_bands_against_its_own_plane(monkeypatch):
    seen = {}

    def record(ends, width, workspace, *args, **kwargs):
        seen["workspace"] = workspace
        return "rows"

    monkeypatch.setattr(aiter_mla, "fp4_rows", record)
    monkeypatch.setattr(aiter_mla, "Fp4MqaRaggedMetadata", lambda *a: a)
    prefill_plane, decode_plane = object(), object()
    builder = SimpleNamespace(
        dcp_world_size=1,
        index_prefill_logits_workspace=prefill_plane,
        index_logits_workspace=decode_plane,
        index_n_heads=32,
        model_runner=SimpleNamespace(
            block_size=64, config=SimpleNamespace(index_cache_layout=None)
        ),
    )
    metadata = SimpleNamespace(block_tables=object())
    out = Builder._prefill_fp4_rows(builder, None, 0, metadata, None, 0, None)
    assert out == "rows"
    assert seen["workspace"] is prefill_plane


class _Plane:
    def __init__(self, capacity, device=None):
        self.capacity = capacity
        self.device = device
        self.nbytes = capacity * 4


def _plane_builder(want, decode):
    return SimpleNamespace(
        _fp4_prefill_plane_capacity=lambda: want,
        index_logits_workspace=decode,
        device="cpu",
    )


@pytest.fixture
def allocations(monkeypatch):
    made = []

    def make(capacity, device):
        made.append(capacity)
        return _Plane(capacity, device)

    monkeypatch.setattr(aiter_mla, "LogitsWorkspace", make)
    return made


def test_no_prefill_plane_outside_fp4_plain_tp(allocations):
    builder = _plane_builder(0, _Plane(1 << 20))
    assert Builder._fp4_prefill_plane(builder) is None
    assert allocations == []


@pytest.mark.parametrize("decode_capacity", [384, 512], ids=["equal", "larger"])
def test_a_decode_plane_as_large_is_reused_not_doubled(allocations, decode_capacity):
    # A large max_num_seqs: the decode plane already holds a step's rows, so
    # the prefill bands against it and no second plane is pinned.
    decode = _Plane(decode_capacity)
    builder = _plane_builder(384, decode)
    assert Builder._fp4_prefill_plane(builder) is decode
    assert allocations == []


@pytest.mark.parametrize(
    "decode", [None, _Plane(64)], ids=["no-decode-plane", "smaller"]
)
def test_a_small_decode_plane_gets_a_prefill_plane_of_its_own(allocations, decode):
    plane = Builder._fp4_prefill_plane(_plane_builder(384, decode))
    assert allocations == [384]
    assert plane is not decode and plane.capacity == 384
