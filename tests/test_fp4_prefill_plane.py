# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""When the sparse MLA builder pins an FP4 prefill logits plane, and how big.

`_fp4_prefill_plane_capacity` decides at init whether every builder allocates a
second logits plane (up to the logits budget per GPU, counted against the KV
pool) for the FP4 prefill to band its rows against. A wrong answer is silent:
an FP8-index deployment would lose that memory for nothing, and an FP4 one
would fall back to bands sized by the decode plane. These pin the predicate and
the size.

The method is exercised unbound on a stub carrying the four attributes it
reads, so the code under test is the shipped code. `aiter_mla` imports aiter at
load, so this file skips whole on a plain runner.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

aiter_mla = pytest.importorskip(
    "atom.model_ops.attentions.aiter_mla",
    reason="the MLA builder's module imports aiter at load",
    exc_type=ImportError,
)
capacity_of = aiter_mla.AiterMLAMetadataBuilder._fp4_prefill_plane_capacity

MAX_MODEL_LEN = 1 << 20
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
    assert capacity_of(_builder(**kwargs)) == 0


@pytest.mark.parametrize("pcp_world", [1, 2])
def test_fp4_plane_holds_a_steps_rows_at_the_model_length(pcp, pcp_world):
    pcp(pcp_world)
    rows = aiter_mla.cdiv(MAX_TOKENS, pcp_world)
    expected = aiter_mla.plane_capacity(rows, MAX_MODEL_LEN)
    got = capacity_of(_builder())
    assert got == expected
    assert got > 0
