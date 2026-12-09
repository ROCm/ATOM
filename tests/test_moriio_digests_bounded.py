# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MORIIO_VERIFY's digests in bounded memory: a whole request's rows
widened to int64 at once (8 bytes a byte, and as many int64 weights) ran a
C192 decode rank out of memory.

The sliced digests must equal the whole-request ones bit for bit: each test
keeps the previous implementation as the reference and runs the new one with
a small slice, so rows span several slices and slices start off the weight
period. CPU tensors stand in for the device ones.
"""

import types

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def conn_mod():
    with atom_under_stubs() as load:
        yield load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


# Not a multiple of the weight period (65521), so slices start anywhere in it.
SLICE = 50_000


@pytest.fixture
def small_slices(conn_mod, monkeypatch):
    """Small slices, so a few rows span several."""
    monkeypatch.setattr(conn_mod, "_DIGEST_CHUNK", SLICE)
    monkeypatch.setattr(conn_mod, "_DIGEST_WEIGHTS", {})
    seen = []
    real = conn_mod._weighted_sum

    def spy(flat, offset=0):
        seen.append(flat.numel())
        return real(flat, offset)

    monkeypatch.setattr(conn_mod, "_weighted_sum", spy)
    return seen


def ref_byte_digests(rows):
    """Each tensor's whole-row digest, its weights from position 0 (the
    previous `_state_digest`)."""
    flat = [row.reshape(-1).view(torch.uint8) for row in rows]
    weights = torch.arange(max(r.numel() for r in flat), dtype=torch.int64) % 65521 + 1
    sums = [torch.sum(r.to(torch.int64) * weights[: r.numel()]) for r in flat]
    return [int(v) for v in torch.stack(sums).tolist()]


def ref_verify_digest(conn, rows):
    """The previous `_verify_digest`: one int64 weight a selected byte, and
    every layer's selected rows widened at once."""
    names = list(conn.layer_name_to_local_kv_cache_metadata)
    sample = conn.kv_caches[names[0]].k_cache
    row_bytes = sample[0].numel() * sample.element_size()
    weights = torch.arange(rows.numel() * row_bytes, dtype=torch.int64) % 65521 + 1
    sums = [
        torch.sum(
            conn.kv_caches[name]
            .k_cache.index_select(0, rows)
            .view(torch.uint8)
            .reshape(-1)
            .to(torch.int64)
            * weights
        )
        for name in names
    ]
    return dict(zip(names, torch.stack(sums).tolist()))


def _rand(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(
        0,
        256,
        (int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size(),),
        dtype=torch.uint8,
        generator=g,
    )
    return raw.view(dtype).reshape(shape)


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.bfloat16, torch.float32, torch.int32]
)
@pytest.mark.parametrize("nbytes", [1, 65521, 65522, 3 * 65521 + 17, 400_000])
def test_a_sliced_sum_equals_the_whole_row_one(conn_mod, small_slices, dtype, nbytes):
    size = max(nbytes // torch.empty((), dtype=dtype).element_size(), 1)
    row = _rand((size,), dtype, 1)
    got = int(conn_mod._weighted_sum(row.reshape(-1).view(torch.uint8)))
    assert got == ref_byte_digests([row])[0]


def test_the_int64_widening_is_one_slice_at_a_time(conn_mod, small_slices, monkeypatch):
    """What runs a rank out of memory is the 8x widening; it never exceeds a
    slice, whatever the row."""
    row = _rand((5 * 65521 + 3,), torch.uint8, 9)
    want = ref_byte_digests([row])[0]
    widened = []
    real_sum = torch.sum

    def spy_sum(x, *a, **k):
        widened.append(x.numel())
        return real_sum(x, *a, **k)

    monkeypatch.setattr(torch, "sum", spy_sum)
    assert int(conn_mod._weighted_sum(row)) == want
    assert max(widened) <= SLICE and len(widened) == -(-row.numel() // SLICE)


@pytest.mark.parametrize("row_shape", [(1000,), (3, 5000), (40000,), (70000,)])
def test_a_selection_digests_as_the_selected_rows_did(
    conn_mod, small_slices, row_shape
):
    """Row sizes below, across and above one slice; ids out of order, repeated."""
    view = _rand((50, *row_shape), torch.bfloat16, 4)
    ids = torch.tensor([7, 3, 3, 49, 0, 12, 33, 8, 21], dtype=torch.int64)
    got = int(conn_mod._select_sum(view, ids))
    assert got == ref_byte_digests([view.index_select(0, ids)])[0]
    row_bytes = view[0].numel() * view.element_size()
    assert max(small_slices) <= max(SLICE, row_bytes)
    assert int(conn_mod._select_sum(view, ids[:0])) == 0


def _connector(conn_mod, caches, block_size):
    conn = object.__new__(conn_mod.MoRIIOConnector)
    conn.kv_cache_block_size = block_size
    conn._state_tp_split = {}
    conn.layer_name_to_local_kv_cache_metadata = {name: {} for name in caches}
    conn.kv_caches = {
        name: types.SimpleNamespace(k_cache=cache) for name, cache in caches.items()
    }
    return conn


BLOCKS = [5, 9, 13, 2, 33, 41, 40, 17, 61]


def test_block_rows_digest_as_before(conn_mod, small_slices):
    """Blocks as rows; every layer's rows hold the same bytes, in any dtype
    (the fp8 KV cache has no arithmetic of its own)."""
    conn = _connector(
        conn_mod,
        {
            "layer.0": _rand((64, 16, 4, 128), torch.bfloat16, 5),  # 16 KB a block
            "layer.1": _rand((64, 16, 4, 256), torch.float8_e4m3fn, 6),
            "layer.2": _rand((64, 16 * 4 * 64), torch.float32, 7),
        },
        block_size=16,
    )
    rows = conn._verify_rows_for(BLOCKS, is_mla=False)
    assert conn._verify_digest(rows) == ref_verify_digest(conn, rows)
    empty = rows[:0]
    assert conn._verify_digest(empty) == ref_verify_digest(conn, empty)


def test_mla_token_rows_digest_as_before(conn_mod, small_slices):
    """MLA indexes tokens, so the selection is many short rows: 576 fp8 bytes
    a token, a slice of them at a time."""
    conn = _connector(
        conn_mod,
        {
            f"layer.{i}": _rand((64 * 64, 576), torch.float8_e4m3fn, 10 + i)
            for i in range(2)
        },
        block_size=64,
    )
    rows = conn._verify_rows_for(BLOCKS, is_mla=True)
    assert rows.numel() * 576 > 4 * SLICE  # several slices
    assert conn._verify_digest(rows) == ref_verify_digest(conn, rows)


def test_state_slots_digest_as_before(conn_mod, small_slices):
    """One slot of each state tensor, a non-contiguous one too, each from
    position 0 as before."""
    conn = _connector(conn_mod, {"layer.0": _rand((4, 8), torch.uint8, 0)}, 2)
    conv = _rand((4, 3, 4096), torch.bfloat16, 20)  # 24 KB a slot
    ssm = _rand((4, 64, 300), torch.float32, 21).transpose(1, 2)  # 75 KB, strided
    conn._state_tensors = {
        "kda.k": (b"k", conv.stride(0) * conv.element_size(), conv),
        "kda.v": (b"v", ssm.stride(0) * ssm.element_size(), ssm),
    }
    for slot in (0, 2):
        want = dict(zip(conn._state_tensors, ref_byte_digests([conv[slot], ssm[slot]])))
        assert conn._state_digest(slot) == want
