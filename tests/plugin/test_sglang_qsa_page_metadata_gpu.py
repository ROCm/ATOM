# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Differential checks against the original torch page-table operation."""

import importlib
from types import SimpleNamespace

import pytest
import torch


def cpu_reference(out, kw):
    """Use the production bridge's torch path on independent CPU copies."""
    bridge = importlib.import_module("atom.plugin.sglang.qwen4_exp_bridge")
    expected = out.to(device="cpu", copy=True)
    bridge._fill_block_tables_into(
        expected,
        pool=SimpleNamespace(req_to_token=kw["pool"].req_to_token.cpu()),
        req_pool_indices=kw["req_pool_indices"].cpu(),
        table_tokens=kw["table_tokens"],
        block_size=kw["block_size"],
        live_bs=kw["live_bs"],
        seq_lens=None if kw["seq_lens"] is None else kw["seq_lens"].cpu(),
    )
    return expected


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def make_inputs(
    *,
    bs=4,
    width=129,
    pages=5,
    live=3,
    block=64,
    dtype=torch.int32,
    no_seq=False,
    strided=False,
):
    # Slot 0 and negative slots are forbidden physical pages. Other entries
    # include both page-aligned and in-page physical token indices.
    raw = torch.arange(7 * width, device="cuda", dtype=torch.int64).reshape(7, width)
    raw = ((raw % 11) - 2) * block + (raw % 7)
    raw = raw.to(dtype)
    if strided:
        backing = torch.full((7, width * 2), 919, device="cuda", dtype=dtype)
        backing[:, ::2].copy_(raw)
        raw = backing[:, ::2]
    ids = torch.tensor(
        [6, 2, -3, 9999, 1, 3, 4, 0][:bs], device="cuda", dtype=torch.int64
    )
    # The invalid fourth index is a pad row and must never be dereferenced.
    if live > 3:
        ids[3] = 0
    seq = torch.tensor(
        [65, 0, 129, 100, 63, 64, 4096, -1][:bs], device="cuda", dtype=torch.int64
    )
    if strided:
        x = torch.zeros(bs * 2, device="cuda", dtype=ids.dtype)
        x[::2].copy_(ids)
        ids = x[::2]
        y = torch.zeros(bs * 2, device="cuda", dtype=seq.dtype)
        y[::2].copy_(seq)
        seq = y[::2]
    # One untouched row after bs catches accidental capacity-buffer writes.
    out = torch.full((bs + 1, pages + 3), 555, device="cuda", dtype=torch.int32)[
        :, :pages
    ]
    return out, {
        "pool": SimpleNamespace(req_to_token=raw),
        "req_pool_indices": ids,
        "table_tokens": pages * block + 3,
        "block_size": block,
        "live_bs": live,
        "seq_lens": None if no_seq else seq,
    }


def assert_pair(out, kw):
    _fill_block_tables_into = importlib.import_module(
        "atom.plugin.sglang.qwen4_exp_bridge"
    )._fill_block_tables_into
    expected = cpu_reference(out, kw)
    source = kw["pool"].req_to_token.clone()
    indices = kw["req_pool_indices"].clone()
    seq = None if kw["seq_lens"] is None else kw["seq_lens"].clone()
    ptr = out.data_ptr()
    _fill_block_tables_into(out, **kw)
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), expected)
    assert out.data_ptr() == ptr
    assert torch.equal(kw["pool"].req_to_token, source)
    assert torch.equal(kw["req_pool_indices"], indices)
    if seq is not None:
        assert torch.equal(kw["seq_lens"], seq)
    return expected


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"live": 0},
        {"live": 4},
        {"live": -1},
        {"live": 20},
        {"width": 1},
        {"width": 0},
        {"pages": 0},
        {"dtype": torch.int64},
        {"no_seq": True},
        {"strided": True},
        {"bs": 1, "live": 1, "width": 16384, "pages": 256},
        {"bs": 0, "live": 0},
    ],
)
def test_frozen_torch_equivalence(case):
    out, kw = make_inputs(**case)
    assert_pair(out, kw)


def test_page_boundaries_and_cast_before_division():
    out, kw = make_inputs(bs=4, live=4, dtype=torch.int64)
    # A value outside int32 wraps before division in the stock implementation.
    kw["pool"].req_to_token[6, 0] = 2**32 + 128
    for values in [[-65, -1, 0, 1], [63, 64, 65, 128], [129, 4096, 2, 100]]:
        kw["seq_lens"].copy_(torch.tensor(values, device="cuda"))
        assert_pair(out, kw)


def test_unsupported_dtype_and_layout_fall_back(caplog):
    metadata = importlib.import_module("atom.plugin.sglang.qsa_page_metadata")
    metadata._warn_gpu_fallback.cache_clear()
    try_fill_qsa_block_tables = metadata.try_fill_qsa_block_tables
    out, kw = make_inputs()
    for target in [
        out.to(torch.int64),
        torch.full(
            (out.shape[0], out.shape[1] * 2), 555, device="cuda", dtype=torch.int32
        )[:, ::2],
    ]:
        before = target.clone()
        assert not try_fill_qsa_block_tables(
            target,
            req_to_token=kw["pool"].req_to_token,
            **{k: v for k, v in kw.items() if k != "pool"},
        )
        assert torch.equal(target, before)
        assert_pair(target, kw)
    warnings = [record for record in caplog.records if record.name == metadata.__name__]
    assert len(warnings) == 1
    assert "torch fallback" in warnings[0].message


def test_graph_replay_reads_new_indices_and_seq_lens():
    _fill_block_tables_into = importlib.import_module(
        "atom.plugin.sglang.qwen4_exp_bridge"
    )._fill_block_tables_into
    out, kw = make_inputs(live=3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _fill_block_tables_into(out, **kw)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _fill_block_tables_into(out, **kw)
    ptr = out.data_ptr()
    for iteration in range(5):
        kw["req_pool_indices"][:3].copy_(
            torch.tensor([iteration % 7, 2, -3], device="cuda")
        )
        kw["seq_lens"][:3].copy_(
            torch.tensor([63 + iteration, 129, iteration], device="cuda")
        )
        expected = cpu_reference(out, kw)
        graph.replay()
        torch.cuda.synchronize()
        assert out.data_ptr() == ptr
        assert torch.equal(out.cpu(), expected)


def test_supported_bridge_uses_fused_route(monkeypatch):
    metadata = importlib.import_module("atom.plugin.sglang.qsa_page_metadata")

    original = metadata.try_fill_qsa_block_tables
    routes = []

    def observed(*args, **kwargs):
        value = original(*args, **kwargs)
        routes.append(value)
        return value

    monkeypatch.setattr(metadata, "try_fill_qsa_block_tables", observed)
    out, kw = make_inputs(bs=1, live=1, width=16384, pages=256)
    assert_pair(out, kw)
    assert routes == [True], "the actual bridge must execute the nonempty fused route"
    bridge = importlib.import_module("atom.plugin.sglang.qwen4_exp_bridge")
    allocated = bridge._eager_block_tables(device=out.device, **kw)
    assert routes == [True, True], "the production allocator must use the fused route"
    assert torch.equal(allocated.cpu(), cpu_reference(allocated, kw))


@pytest.mark.parametrize("no_seq", [False, True])
def test_live_batch_and_table_width_changes_reuse_one_kernel(no_seq):
    metadata = importlib.import_module("atom.plugin.sglang.qsa_page_metadata")
    kernel = metadata._fill_qsa_block_tables_kernel
    cache = kernel.device_caches[torch.cuda.current_device()][0]
    saved = dict(cache)
    # Isolate variants warmed by other cases, without touching the disk cache.
    cache.clear()
    try:
        for iteration, (live, pages) in enumerate(
            zip((0, 1, 2, 3, 4, 7, 8, 3, 0), (1, 2, 5, 31, 33, 129, 257, 512, 513))
        ):
            _, kw = make_inputs(
                bs=8,
                live=8,
                no_seq=no_seq,
                width=32768 - iteration * 64,
                strided=bool(iteration % 2),
            )
            # Vary the output width and the pool, index and sequence strides.
            # This includes contexts beyond 2048 tokens and a source-width clamp.
            out = torch.full((9, pages + 3), 555, device="cuda", dtype=torch.int32)[
                :, :pages
            ]
            kw["live_bs"] = live
            kw["table_tokens"] = pages * kw["block_size"] + 3
            assert_pair(out, kw)
            assert (
                len(cache) == 1
            ), f"live_bs={live}, pages={pages} created a new JIT variant"
    finally:
        cache.clear()
        cache.update(saved)
