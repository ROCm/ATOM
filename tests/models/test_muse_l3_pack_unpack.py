# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for the fused 2240 B pack/unpack of ``l3_experts``."""

from __future__ import annotations

import pytest
import torch

from atom.models.muse_spark import l3_experts as l3

# The gathered row layout as a contract, written out independently of the
# implementation: E4M3 bytes 2048 | e8m0 scales 128 | int32 ids 32 | fp32 scores 32.
FP4_BYTES, SCALE_BYTES, ID_BYTES, SCORE_BYTES = 2048, 128, 32, 32
ROW_BYTES = FP4_BYTES + SCALE_BYTES + ID_BYTES + SCORE_BYTES  # 2240
ROW_BF16 = ROW_BYTES // 2


def _original_pack(a1, sc, ids, scores, num_rows):
    """Independent reference: concatenate the four column blocks along the row."""
    a1_u8 = a1.contiguous().view(torch.uint8).reshape(num_rows, FP4_BYTES)
    sc_u8 = sc.contiguous().view(torch.uint8).reshape(num_rows, SCALE_BYTES)
    ids_u8 = (
        ids.to(torch.int32).contiguous().view(torch.uint8).reshape(num_rows, ID_BYTES)
    )
    scores_u8 = (
        scores.float().contiguous().view(torch.uint8).reshape(num_rows, SCORE_BYTES)
    )
    return torch.cat((a1_u8, sc_u8, ids_u8, scores_u8), dim=1).view(torch.bfloat16)


def _original_unpack(pk, num_rows):
    """Independent reference: slice the four column blocks back out."""
    u8 = pk.contiguous().view(torch.uint8)[:num_rows]
    a1 = u8[:, :FP4_BYTES].contiguous()
    sc = u8[:, FP4_BYTES : FP4_BYTES + SCALE_BYTES].contiguous()
    ids = u8[
        :, FP4_BYTES + SCALE_BYTES : FP4_BYTES + SCALE_BYTES + ID_BYTES
    ].contiguous()
    ids = ids.view(torch.int32).reshape(num_rows, ID_BYTES // 4)
    sc_f = u8[:, FP4_BYTES + SCALE_BYTES + ID_BYTES :].contiguous()
    scores = sc_f.view(torch.float32).reshape(num_rows, SCORE_BYTES // 4)
    return a1, sc, ids, scores


def _inputs(num_rows, seed=0, ids_dtype=torch.int64, scores_dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    a1 = torch.randint(0, 256, (num_rows, l3.FP4_BYTES), generator=g, dtype=torch.uint8)
    sc = torch.randint(
        0, 256, (num_rows, l3.SCALE_BYTES), generator=g, dtype=torch.uint8
    )
    ids = torch.randint(0, 256, (num_rows, l3.TOP_K), generator=g).to(ids_dtype)
    if scores_dtype == torch.bfloat16:
        scores = torch.randn(num_rows, l3.TOP_K, generator=g).to(torch.bfloat16)
    else:
        scores = torch.randn(num_rows, l3.TOP_K, generator=g, dtype=torch.float32)
    return a1, sc, ids, scores


def test_row_layout_constants():
    assert l3.ROW_BYTES == ROW_BYTES == 140 * 16 == l3._ROW_VECS * l3._VEC_BYTES
    assert l3.ROW_BF16 == ROW_BF16 and l3.ROW_I32 == ROW_BYTES // 4
    assert (l3._OFF_SC, l3._OFF_ID, l3._OFF_SCORE) == (
        FP4_BYTES,
        FP4_BYTES + SCALE_BYTES,
        FP4_BYTES + SCALE_BYTES + ID_BYTES,
    )
    assert l3._SC_VECS + l3._ID_VECS + l3._SCORE_VECS == 12
    assert l3._PACK_THREADS == 128 == l3.FP4_BYTES // l3._VEC_BYTES


def test_pack_unpack_fallback_matches_independent_reference():
    for num_rows in (0, 1, 5, 33):
        for idt, sdt in (
            (torch.int32, torch.float32),
            (torch.int64, torch.bfloat16),
            (torch.float32, torch.float32),
        ):
            a1, sc, ids, scores = _inputs(num_rows, num_rows + 3, idt, sdt)
            got = l3.pack_arrays(a1, sc, ids, scores)
            want = _original_pack(a1, sc, ids, scores, num_rows)
            assert got.dtype is torch.bfloat16 and got.shape == (num_rows, ROW_BF16)
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    total, num_rows = 16, 11
    a1, sc, ids, scores = _inputs(total, 19)
    pk = _original_pack(a1, sc, ids, scores, total)
    got = l3.unpack_packed(pk, num_rows)
    for g, w in zip(got, _original_unpack(pk, num_rows)):
        assert torch.equal(g, w)
    # Empty / short-rows and preallocated out buffers keep the tail untouched.
    for rows, pk_rows in ((0, 0), (1, 1), (5, 13)):
        pk2 = _original_pack(a1, sc, ids, scores, total)[:pk_rows]
        for g, w in zip(l3.unpack_packed(pk2, rows), _original_unpack(pk2, rows)):
            assert torch.equal(g, w)
    out = (
        torch.full((total, l3.FP4_BYTES), 0xAA, dtype=torch.uint8),
        torch.full((total, l3.SCALE_BYTES), 0xBB, dtype=torch.uint8),
        torch.full((total, l3.TOP_K), -7, dtype=torch.int32),
        torch.full((total, l3.TOP_K), -3.5, dtype=torch.float32),
    )
    got = l3.unpack_packed(pk, num_rows, out=out)
    for g, buf, tail in zip(got, out, (0xAA, 0xBB, -7, -3.5)):
        assert g.data_ptr() == buf.data_ptr() and g.shape[0] == num_rows
        assert bool((buf[num_rows:] == tail).all())


def test_non_contiguous_inputs_fall_back():
    total, num_rows = 9, 6
    a1, sc, ids, scores = _inputs(total, 7)
    a1s = torch.cat([a1, a1], 1)[:, : l3.FP4_BYTES]
    scs = torch.cat([sc, sc], 1)[:, : l3.SCALE_BYTES]
    idss = torch.cat([ids, ids], 1)[:, : l3.TOP_K]
    sss = torch.cat([scores, scores], 1)[:, : l3.TOP_K]
    assert not any(x.is_contiguous() for x in (a1s, scs, idss, sss))
    got = l3.pack_arrays(a1s, scs, idss, sss)
    assert torch.equal(
        got.view(torch.uint8),
        _original_pack(a1, sc, ids, scores, total).view(torch.uint8),
    )
    pk = _original_pack(a1, sc, ids, scores, total)
    pks = torch.cat([pk, pk], 1)[:, : l3.ROW_BF16]
    assert not pks.is_contiguous()
    for g, w in zip(l3.unpack_packed(pks, num_rows), _original_unpack(pks, num_rows)):
        assert torch.equal(g, w)


class _FakeTensor:
    def __init__(self, **kw):
        self.is_cuda = kw.get("cuda", True)
        self.device = kw.get("device", "cuda:0")
        self._contiguous = kw.get("contiguous", True)
        self._elem = kw.get("element_size", 1)
        self.dtype = kw.get("dtype", torch.uint8)
        self.shape = kw.get("shape", (4,))
        self._ptr = kw.get("ptr", 0x1000)

    def is_contiguous(self):
        return self._contiguous

    def element_size(self):
        return self._elem

    def data_ptr(self):
        return self._ptr

    def dim(self):
        return len(self.shape)


def test_kernel_eligibility_gates_and_cpu_fallback():
    num_rows = 4
    good = [
        _FakeTensor(shape=(num_rows, l3.FP4_BYTES)),
        _FakeTensor(shape=(num_rows, l3.SCALE_BYTES)),
        _FakeTensor(dtype=torch.int32, element_size=4, shape=(num_rows, l3.TOP_K)),
        _FakeTensor(dtype=torch.float32, element_size=4, shape=(num_rows, l3.TOP_K)),
    ]
    assert l3._pack_kernel_ok(*good, num_rows)
    assert not l3._pack_kernel_ok(*good, 0)
    base = {"shape": (num_rows, l3.FP4_BYTES)}
    for idx, kw in (
        (0, {"contiguous": False}),
        (1, {"cuda": False}),
        (2, {"ptr": 0x1004}),
        (3, {"dtype": torch.float16}),
    ):
        objs = list(good)
        objs[idx] = _FakeTensor(**{**base, **kw})
        assert not l3._pack_kernel_ok(*objs, num_rows), kw
    pk = _FakeTensor(dtype=torch.bfloat16, element_size=2, shape=(8, l3.ROW_BF16))
    assert l3._unpack_kernel_ok(pk, 6)
    assert not l3._unpack_kernel_ok(pk, 0) and not l3._unpack_kernel_ok(pk, 9)
    for kw in (
        {"contiguous": False},
        {"cuda": False},
        {"dtype": torch.float32},
        {"shape": (8, l3.ROW_BF16 + 1)},
        {"ptr": 0x1008},
    ):
        base2 = {
            "dtype": torch.bfloat16,
            "element_size": 2,
            "shape": (8, l3.ROW_BF16),
            **kw,
        }
        assert not l3._unpack_kernel_ok(_FakeTensor(**base2), 6), kw
    a1, sc, ids, scores = _inputs(num_rows, 31, torch.int32, torch.float32)
    assert not l3._pack_kernel_ok(a1, sc, ids, scores, num_rows)


def test_launch_errors_are_not_swallowed(monkeypatch):
    num_rows = 4
    a1, sc, ids, scores = _inputs(num_rows, 31, torch.int32, torch.float32)
    want_pk = _original_pack(a1, sc, ids, scores, num_rows)

    def boom(*args, **kwargs):
        raise ImportError("flydsl absent")

    monkeypatch.setattr(l3, "_pack_kernel_ok", lambda *a, **k: True)
    monkeypatch.setattr(l3, "_pack_launch", boom)
    with pytest.raises(ImportError):
        l3.pack_arrays(a1, sc, ids, scores)

    monkeypatch.setattr(l3, "_unpack_kernel_ok", lambda *a, **k: True)
    monkeypatch.setattr(l3, "_unpack_launch", boom)
    with pytest.raises(ImportError):
        l3.unpack_packed(want_pk, 3)
