# SPDX-License-Identifier: MIT
"""A captured MLA verify gives every query a non-negative causal key extent.

`publish_capture_layout` fills a decode graph's warmup layout. One key a
request is enough for a q = 1 decode, but a causal verify masks query i of q
to keys [0, ctx - q + i]; the persistent asm kernel memory-faulted on the
negative extents of a q = 5 verify at TP1 (DP attention + DSpark). Host-side
only: the rows the builder writes, not the kernel.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from aiter_stub import atom_without_aiter

aiter_mla = None


@pytest.fixture(scope="module", autouse=True)
def _aiter_mla():
    global aiter_mla
    with atom_without_aiter() as load:
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        yield


def _builder(*, dcp=1, sparse=False, block_size=1, rows=64):
    var = {
        name: SimpleNamespace(np=np.full(rows, -7, dtype=np.int32))
        for name in ("context_lens", "kv_indptr", "slot_mapping", "kv_last_page_lens")
    }
    if dcp > 1:
        var["g_kv_indptr"] = SimpleNamespace(np=np.full(rows, -7, dtype=np.int32))
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    b.model_runner = SimpleNamespace(forward_vars=var)
    b.dcp_world_size, b.is_sparse, b.block_size = dcp, sparse, block_size
    b._publishes_dcp_local_lens = False
    return b, var


def test_a_verify_capture_gives_each_request_q_keys():
    b, var = _builder()
    counts = b._capture_layout_counts(4, 5)
    assert list(var["context_lens"].np[:4]) == [5] * 4
    assert list(var["kv_indptr"].np[:5]) == [0, 5, 10, 15, 20]
    assert counts["context_lens"] == 4 and counts["kv_indptr"] == 5


@pytest.mark.parametrize(
    "kwargs, q", [({}, 1), ({"dcp": 8}, 5), ({"block_size": 16}, 5)]
)
def test_other_captures_keep_one_key_a_request(kwargs, q):
    # A paged verify is left as it was: its q keys would also need
    # `kv_last_page_lens`, and it is not the capture that faulted.
    b, var = _builder(**kwargs)
    b._capture_layout_counts(4, q)
    assert list(var["context_lens"].np[:4]) == [1] * 4
    assert list(var["kv_indptr"].np[:5]) == [0, 1, 2, 3, 4]
