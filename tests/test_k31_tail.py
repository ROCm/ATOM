# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_K31_TAIL without a GPU: what is refused, the taps' join, the MLA work plans that
are left out, and `window.hip`'s key arithmetic against the page tables it is given. The
kernels against the launches they replace: tests/gpu/test_k31_tail.py."""

import math
import re
import types
from pathlib import Path

import dspark_ring_reference as ring_ref
import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).parents[1] / "atom/model_ops/k31_tail"
SHAPE = {
    "num_heads": 96,
    "num_kv_heads": 16,
    "head_size": 64,
    "block_rows": 6,
    "window": 2048,
    "page_tokens": 64,
    "ring_tokens": 2176,
    "kv_dtype": torch.float8_e4m3fn,
}


@pytest.fixture(scope="module", autouse=True)
def _modules():
    """The modules under test, imported against the suite's AITER stand-ins."""
    global tail_ops, draft, aiter_mla
    with atom_under_stubs() as load:
        tail_ops = load("atom.model_ops.k31_tail")
        draft = load("atom.models.dspark_draft")
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        yield


def test_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_K31_TAIL", raising=False)
    assert envs.ATOM_K31_TAIL is False
    monkeypatch.setenv("ATOM_K31_TAIL", "1")
    assert envs.ATOM_K31_TAIL is True


@pytest.mark.parametrize(
    "change",
    [
        {"num_heads": 12, "num_kv_heads": 2},
        {"head_size": 128},
        {"block_rows": 9},
        {"block_rows": 0},
        {"kv_dtype": torch.bfloat16},
        {"page_tokens": 24},
        {"ring_tokens": 2112},
        {"ring_tokens": 2180},
    ],
)
def test_a_ring_the_kernel_cannot_read_is_refused(change):
    assert tail_ops.window_refusal(**SHAPE) is None
    assert tail_ops.window_refusal(**{**SHAPE, **change}) is not None


def test_a_cpu_ring_keeps_the_stock_read():
    kv = torch.zeros(4 * 34, 64, 16, 64, dtype=torch.float8_e4m3fn)
    assert tail_ops.window_read(kv, kv, softmax_scale=0.125, **SHAPE) is None


@pytest.mark.parametrize("rows", [1, 2, 6, 8])
def test_the_window_kernel_reads_the_keys_of_the_page_tables(rows):
    """`window.hip` finds a request's keys from its first row's table alone and gives
    every row a range lo .. hi of them: the same ring rows, in the same order, as each
    row's own table and count (`fill_ring_rows`) under the window mask."""
    source = (ROOT / "window.hip").read_text()
    waves = int(re.search(r"WAVES = (\d+)", source).group(1))
    W, E = 2048, 64
    R = -(-(W + E + 2 * rows) // E) * E
    pages = R // E
    keys = W + E - 1 + rows - 1
    tiles = math.ceil(math.ceil(keys / 16) / waves) * waves
    rng = np.random.default_rng(rows)
    for trial in range(40):
        slot = int(rng.integers(0, 20))
        anchor = int(rng.integers(0, 3000) if trial % 2 else rng.integers(0, 900000))
        avail = 0 if trial % 3 else max(0, anchor - int(rng.integers(0, 2000)))
        tables, lens = [], []
        for i in range(rows):
            pos = anchor + 1 + i
            first = max(pos - W + 1, 0)
            base = -(-avail // E) if avail > first else first // E
            base = min(base, pos // E)
            cols = ring_ref_cols(W, E)
            tables.append([slot * pages + (base + c) % pages for c in range(cols)])
            lens.append(pos - base * E + 1)
        # the kernel
        start = tables[0][0] % pages * E
        inner = max(max(i + lens[0] - lens[i], lens[0] + i - W) for i in range(rows))
        for i in range(rows):
            hi = lens[0] - 1 + i
            lo = max(i + lens[0] - lens[i], hi - W + 1)
            assert 0 <= lo <= hi < tiles * 16
            assert lo <= inner and hi >= lens[0] - 1
            u = np.arange(lo, hi + 1)
            r = start + u
            assert r.max() < 2 * R
            assert start + keys // 16 * 16 + 15 < 2 * R  # what an unused tile reads
            kernel = tables[0][0] // pages * R + np.where(r >= R, r - R, r)
            # the row's own table under aiter's window mask
            j = np.arange(max(0, lens[i] - W), lens[i])
            table = np.array(tables[i])[j // E] * E + j % E
            np.testing.assert_array_equal(kernel, table)


def ring_ref_cols(window, page):
    from atom.spec_decode.dspark_window_ring import window_table_cols

    assert ring_ref  # the torch chain the tables' kernel is checked against
    return window_table_cols(window, page)


def test_workgroups_cover_every_head_once_and_pair_neighbours():
    """Workgroup g is kv head h of request b; g and g + 8 (one XCD) hold h and h + 1."""
    place = [(g >> 4, (g & 7) << 1 | g >> 3 & 1) for g in range(16 * 9)]
    assert sorted(place) == [(b, h) for b in range(9) for h in range(16)]
    for g in range(16 * 9):
        if g & 8 == 0:
            assert place[g + 8] == (place[g][0], place[g][1] + 1)


def test_side_by_side_taps_are_joined_without_a_copy():
    whole = torch.arange(6 * 12.0).view(6, 12)
    taps = [t[:4] for t in whole.split(4, dim=1)]
    joined = draft.DSparkDraftModel.concat_taps(taps)
    assert joined.data_ptr() == whole.data_ptr() and joined.is_contiguous()
    assert torch.equal(joined, whole[:4])
    apart = [t.clone() for t in taps]
    for other in (apart, taps[::-1], [taps[0], taps[2]], [taps[0], taps[1][:3]]):
        assert draft.side_by_side(other) is None
    assert torch.equal(draft.DSparkDraftModel.concat_taps(apart), whole[:4])


def _builder(monkeypatch, *, tail, sparse=(True, True), dcp=1):
    monkeypatch.setenv("ATOM_K31_TAIL", "1" if tail else "0")
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    layers = {}
    for i, is_sparse in enumerate(sparse):
        impl = object.__new__(aiter_mla.MLAAttention)
        torch.nn.Module.__init__(impl)
        impl.is_sparse_mla = is_sparse
        layers[f"layer_{i}"] = types.SimpleNamespace(impl=impl)
    layers["other"] = types.SimpleNamespace()
    config = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(static_forward_context=layers)
    )
    names = aiter_mla.PERSISTENT_WORK_BUFFERS
    var = {p + n: torch.zeros(1) for n in names for p in ("", "sparse_mtp_")}
    var["sparse_kv_indptr"] = types.SimpleNamespace(np=np.zeros(64, dtype=np.int32))
    b.model_runner = types.SimpleNamespace(config=config, forward_vars=var)
    b.dcp_world_size = dcp
    b.sparse_dcp_metadata_rebuild = False
    return b, var


def test_the_dense_plan_goes_only_when_no_layer_reads_it(monkeypatch):
    assert _builder(monkeypatch, tail=True)[0]._skips_dense_plan()
    assert not _builder(monkeypatch, tail=False)[0]._skips_dense_plan()
    assert not _builder(monkeypatch, tail=True, sparse=(True, False))[
        0
    ]._skips_dense_plan()
    assert not _builder(monkeypatch, tail=True, sparse=())[0]._skips_dense_plan()
    assert not _builder(monkeypatch, tail=True, dcp=2)[0]._skips_dense_plan()
    b, var = _builder(monkeypatch, tail=True)
    held = b._unplanned_dense_buffers()
    assert held["work_info_set"] is var["work_info_set"]


def test_the_sparse_plan_is_built_when_its_inputs_change(monkeypatch):
    b, var = _builder(monkeypatch, tail=True)
    built = []

    def build(num_tokens, graph_tokens):
        b._sparse_mtp_held = None  # as the real one does
        built.append((num_tokens, graph_tokens))
        return {"rows": num_tokens}

    b._set_mla_persistent_worker_buffers_sparse_mtp = build
    counts = var["sparse_kv_indptr"].np
    counts[:] = np.arange(64) * 2048
    assert b._sparse_mtp_plan(63, 63) == {"rows": 63}
    assert b._sparse_mtp_plan(63, 63) == {"rows": 63}
    assert len(built) == 1
    counts[5:] -= 7  # a row with fewer keys than the top-k
    b._sparse_mtp_plan(63, 63)
    assert len(built) == 2
    b._sparse_mtp_plan(56, 63)
    assert len(built) == 3
    build(7, 7)  # a capture builds into the same buffers
    b._sparse_mtp_plan(56, 63)
    assert len(built) == 5
    var["sparse_mtp_work_info_set"] = torch.zeros(1)  # other buffers
    b._sparse_mtp_plan(56, 63)
    assert len(built) == 6


def test_the_sparse_plan_is_rebuilt_every_step_without_the_switch(monkeypatch):
    b, _ = _builder(monkeypatch, tail=False)
    built = []
    b._set_mla_persistent_worker_buffers_sparse_mtp = lambda *a: built.append(a)
    for _ in range(3):
        b._sparse_mtp_plan(63, 63)
    assert len(built) == 3
