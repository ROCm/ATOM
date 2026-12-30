# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MLA_SKIP_UNREAD_VERIFY_INDICES: a sparse MTP verify step under DCP builds
no `kv_indices` where no layer reads them, and gathers the indexer's per-token
block-table rows only when what they are gathered from changed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

Q, COLS = 4, 6


@pytest.fixture(scope="module")
def atom():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            mla=load("atom.model_ops.attention_mla"),
            builder=load("atom.model_ops.attentions.aiter_mla"),
            backends=load("atom.model_ops.attentions.backends"),
            tables=load("atom.utils.block_tables"),
            utils=load("atom.utils"),
        )


@pytest.fixture(autouse=True)
def switch(atom, monkeypatch):
    monkeypatch.setattr(atom.builder, "SKIP_UNREAD_VERIFY_INDICES", True)


def layers(atom, *sparse):
    impls = []
    for each in sparse:
        impl = atom.mla.MLAAttention.__new__(atom.mla.MLAAttention)
        torch.nn.Module.__init__(impl)
        impl.is_sparse_mla = each
        impls.append(impl)
    return torch.nn.ModuleList(impls)


def builder_of(atom, sparse=(True, True), drafter="block", **change):
    def buffer(*shape):
        return atom.utils.CpuGpuBuffer(
            *shape, dtype=torch.int32, device="cpu", pin_memory=False
        )

    b = object.__new__(atom.builder.AiterMLAMetadataBuilder)
    runner = SimpleNamespace(
        model=layers(atom, *sparse),
        forward_vars={
            "block_tables": buffer(4, COLS),
            "batch_id_per_q_token": buffer(16),
        },
    )
    if drafter is not None:
        runner.drafter = SimpleNamespace(
            is_block_drafter=drafter == "block", model=layers(atom, True)
        )
    vars(b).update(
        model_runner=runner,
        is_sparse=True,
        dcp_world_size=8,
        index_kpool=1,
        kv_format=None,
        block_ratio=1,
        indexes_by_token_table=True,
        _token_block_tables_gpu=torch.full((16, COLS), -7, dtype=torch.int32),
    )
    vars(b).update(change)
    return b


def finish(atom, monkeypatch, b, q=Q, dummy=False):
    """Whether `finish_decode` launched the `kv_indices` kernel."""
    launched = []
    monkeypatch.setattr(
        atom.backends.CommonAttentionBuilder, "finish_decode", lambda *a: None
    )
    monkeypatch.setattr(
        atom.builder, "kv_indices_generate_triton", lambda *a: launched.append(a)
    )
    for name in (
        "_attach_selection",
        "_sparse_mtp_plan",
        "set_mla_persistent_worker_buffers",
        "_build_token_block_tables",
        "_decode_index_rows",
        "_mtp_index_rows",
    ):
        monkeypatch.setattr(b, name, lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(b, "decode_spans", lambda batch: (None, None, None))
    batch = SimpleNamespace(
        total_seqs_num_decode=1,
        total_tokens_num_decode=q,
        total_tokens_num=q,
        is_dummy_run=dummy,
    )
    md = SimpleNamespace(
        block_tables=None,
        kv_indices=None,
        kv_indptr=None,
        max_seqlen_k=0,
        kv_format_step=None,
    )
    b.finish_decode(batch, md, 1, q, q)
    return bool(launched)


def test_a_sparse_verify_under_dcp_builds_no_kv_indices(atom, monkeypatch):
    assert not finish(atom, monkeypatch, builder_of(atom))
    assert not finish(atom, monkeypatch, builder_of(atom, drafter=None))


def test_switched_off_it_builds_them(atom, monkeypatch):
    monkeypatch.setattr(atom.builder, "SKIP_UNREAD_VERIFY_INDICES", False)
    assert finish(atom, monkeypatch, builder_of(atom))


@pytest.mark.parametrize(
    "change",
    [
        {"sparse": (True, False)},
        {"sparse": ()},
        {"drafter": "mtp"},
        {"dcp_world_size": 1},
        {"index_kpool": 4},
        {"kv_format": SimpleNamespace()},
    ],
)
def test_a_reader_keeps_them(atom, monkeypatch, change):
    assert finish(atom, monkeypatch, builder_of(atom, **change))


def test_a_dummy_run_and_a_plain_decode_build_them(atom, monkeypatch):
    assert finish(atom, monkeypatch, builder_of(atom), dummy=True)
    b = builder_of(atom)
    b._decode_runs_persistent = lambda: False
    assert finish(atom, monkeypatch, b, q=1)


def step(atom, b, tables, ids, publish=True):
    """One step's staging and gather; whether it gathered, and the rows."""
    var = b.model_runner.forward_vars
    state = atom.tables.block_table_state(var["block_tables"])
    state.prepare([np.asarray(row, np.int32) for row in tables])
    var["batch_id_per_q_token"].np[: len(ids)] = ids
    var["batch_id_per_q_token"].copy_to_gpu(len(ids))
    if publish:
        state.publish(len(tables))
    gathers, real = [], torch.index_select

    def index_select(*args, **kwargs):
        gathers.append(args)
        return real(*args, **kwargs)

    md = SimpleNamespace(block_tables=var["block_tables"].gpu[: len(tables)])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "index_select", index_select)
        b._build_token_block_tables(md, len(ids), Q)
    return bool(gathers), md.token_block_tables


def rows_of(tables, ids):
    padded = [list(row) + [0] * (COLS - len(row)) for row in tables]
    return [padded[max(i, 0)] for i in ids]


def test_the_rows_are_gathered_when_their_source_changed(atom):
    b, one, two = builder_of(atom), [[3, 4]], [[3, 4], [9]]
    ids = [0] * Q
    for tables, tokens, gathers in [
        (one, ids, True),
        (one, ids, False),
        ([[3, 4, 5]], ids, True),  # a page more
        ([[3, 4, 5]], ids, False),
        ([[3, 4]], ids, True),  # a page less
        (two, ids + [1] * Q, True),
        (two, ids + [1] * Q, False),
        (two, ids + [1, 1, -1, -1], True),  # the same table, other tokens
        (one, ids, True),
    ]:
        did, rows = step(atom, b, tables, tokens)
        assert did is gathers
        assert rows.tolist() == rows_of(tables, tokens)


def test_switched_off_every_step_gathers(atom, monkeypatch):
    monkeypatch.setattr(atom.builder, "SKIP_UNREAD_VERIFY_INDICES", False)
    b = builder_of(atom)
    assert [step(atom, b, [[3, 4]], [0] * Q)[0] for _ in range(3)] == [True] * 3


def test_a_table_that_is_not_on_the_device_is_never_the_one_held(atom):
    b, ids = builder_of(atom), [0] * Q
    assert step(atom, b, [[3, 4]], ids)[0]
    assert step(atom, b, [[3, 5]], ids, publish=False)[0]
    assert step(atom, b, [[3, 5]], ids)[0]
    assert not step(atom, b, [[3, 5]], ids)[0]


def test_a_capture_leaves_no_rows_to_keep(atom, monkeypatch):
    """A capture may record the gather without running it."""
    b, ids = builder_of(atom), [0] * Q
    assert step(atom, b, [[3, 4]], ids)[0]
    assert b._token_rows_source is not None

    class Stop(Exception):
        pass

    def stop(*args):
        assert b._token_rows_source is None
        raise Stop

    buffers = b.model_runner.forward_vars
    held = buffers["batch_id_per_q_token"]
    monkeypatch.setattr(b, "model_runner", SimpleNamespace(forward_vars=Always(held)))
    for name in (
        "_check_metadata_writable",
        "publish_capture_layout",
        "set_mla_persistent_worker_buffers",
        "_set_mla_persistent_worker_buffers_sparse_mtp",
        "_build_token_block_tables",
    ):
        monkeypatch.setattr(b, name, lambda *a, **k: {})
    monkeypatch.setattr(b, "_attach_selection", stop)
    b._publishes_dcp_local_lens, b._indexer_fp4, b.dtype_q = False, False, None
    with pytest.raises(Stop):
        b.build_for_cudagraph_capture(1)


class Always(dict):
    """Every buffer a capture names, one tensor behind them all."""

    def __init__(self, buffer):
        super().__init__(mtp_k=Q - 1)
        self.buffer = buffer

    def __missing__(self, name):
        return self.buffer
