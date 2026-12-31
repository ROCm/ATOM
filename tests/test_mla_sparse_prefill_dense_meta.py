# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A cached prefill run sparse sends no sparse MLA layer down the dense
cached-prefix branch, so the builder skips the metadata only that branch
reads -- unless some layer forwarding under the prefill's metadata is dense."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module", autouse=True)
def _modules():
    """The builder's modules: AITER's stand-ins on the CPU job, so CI runs this."""
    global MLAAttention, aiter_mla, backends
    with atom_without_aiter() as load:
        MLAAttention = load("atom.model_ops.attention_mla").MLAAttention
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        backends = load("atom.model_ops.attentions.backends")
        yield


def _mla(sparse: bool):
    impl = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(impl)
    impl.is_sparse_mla = sparse
    return impl


def _model(*sparse: bool) -> torch.nn.Module:
    return torch.nn.ModuleList([_mla(s) for s in sparse])


def _builder(runner, dcp_world_size=8, kv_shuffled=True):
    builder = aiter_mla.AiterMLAMetadataBuilder.__new__(
        aiter_mla.AiterMLAMetadataBuilder
    )
    builder.model_runner = runner
    builder.dcp_rank, builder.dcp_world_size = 0, dcp_world_size
    builder.kv_shuffled = kv_shuffled
    builder.attn_prefill_chunk_size = 16
    builder.block_ratio = 1
    builder._sparse_prefill_staged = {"": None}
    return builder


def _runner(model, drafter=None):
    runner = SimpleNamespace(
        model=model,
        forward_vars={"block_tables": SimpleNamespace(gpu=torch.zeros(4, 4))},
    )
    if drafter is not None:
        runner.drafter = drafter
    return runner


def _finish(monkeypatch, builder, run_sparse):
    monkeypatch.setattr(backends, "build_batch_ids_device", lambda *a, **k: None)
    monkeypatch.setattr(aiter_mla, "kv_indices_generate_triton", lambda *a: None)
    built = []
    builder._build_mla_chunk_meta_dcp = lambda batch: built.append("dcp") or "meta"
    builder._build_mla_chunk_meta = lambda batch: built.append("chunk") or "meta"
    builder._build_mla_chunk_meta_shuffle = lambda batch, prefix: (
        built.append("chunk") or "meta"
    )
    builder._attach_kv_shuffled_prefill_meta = lambda *a: built.append("csr")
    builder._sparse_prefill_staged = {"": None}
    batch = SimpleNamespace(scheduled_bs=1, cached_lens=np.array([64]))
    attn_metadata = SimpleNamespace(
        has_cached=True,
        run_sparse=run_sparse,
        context_lens=None,
        total_kv=80,
        kv_indices=None,
        kv_indptr=None,
        max_seqlen_k=80,
    )
    builder._finish_prefill_batch(batch, attn_metadata)
    return built, attn_metadata


def _dspark():
    return SimpleNamespace(is_block_drafter=True, model=_model(False))


@pytest.mark.parametrize("dcp_world_size", [1, 8])
def test_a_sparse_cached_prefill_builds_no_dense_prefix_metadata(
    monkeypatch, dcp_world_size
):
    """K3.1: every MLA layer of the target is sparse, and DSpark's dense ones
    run as a decode."""
    runner = _runner(_model(True, True), drafter=_dspark())
    builder = _builder(runner, dcp_world_size)
    built, attn_metadata = _finish(monkeypatch, builder, run_sparse=True)
    assert built == []
    assert not hasattr(attn_metadata, "mla_chunk_meta")


@pytest.mark.parametrize("dcp_world_size", [1, 8])
def test_a_dense_cached_prefill_still_builds_it(monkeypatch, dcp_world_size):
    runner = _runner(_model(True, True), drafter=_dspark())
    builder = _builder(runner, dcp_world_size)
    built, attn_metadata = _finish(monkeypatch, builder, run_sparse=False)
    assert built == (["dcp", "csr"] if dcp_world_size > 1 else ["chunk", "csr"])
    assert attn_metadata.mla_chunk_meta == "meta"


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: _runner(_model(True, False)), id="dense target layer"),
        pytest.param(
            lambda: _runner(
                _model(True),
                drafter=SimpleNamespace(is_block_drafter=False, model=_model(False)),
            ),
            id="dense drafter run as a prefill",
        ),
        pytest.param(lambda: _runner(torch.nn.Linear(2, 2)), id="no MLA layer"),
    ],
)
def test_a_dense_layer_keeps_it_on_a_sparse_step(monkeypatch, make):
    runner = make()
    runner.forward_vars = {"block_tables": SimpleNamespace(gpu=torch.zeros(4, 4))}
    built, _ = _finish(monkeypatch, _builder(runner), run_sparse=True)
    assert built == ["dcp", "csr"]


def test_the_layers_are_scanned_once():
    """The scan runs at the first cached sparse prefill, not every step."""
    scans = []

    class Counted(torch.nn.ModuleList):
        def modules(self):
            scans.append(1)
            return super().modules()

    runner = _runner(Counted([_mla(True)]), drafter=_dspark())
    builder = _builder(runner)
    assert builder._has_dense_prefill_layer is False
    assert builder._has_dense_prefill_layer is False
    assert len(scans) == 1


def test_the_skip_comes_after_the_sparse_and_token_metadata(monkeypatch):
    """The skip returns only past what sparse layers and the drafter read:
    the staged sparse prefill (indexer metadata, work plan, index rows) and
    the token CSR are still built."""
    runner = _runner(_model(True, True), drafter=_dspark())
    builder = _builder(runner)
    done = []
    monkeypatch.setattr(
        aiter_mla, "kv_indices_generate_triton", lambda *a: done.append("token csr")
    )
    builder._build_dcp_indexer_prefill_meta = lambda *a: done.append("indexer")
    builder._dcp_sparse_prefill_mode = "q"
    builder.sparse_prefill_num_heads = 64
    builder._sparse_prefill_work_plan = lambda *a: done.append("plan")
    builder._finish_prefill_index_rows = lambda *a: done.append("rows")
    staged = SimpleNamespace(
        index_rows=SimpleNamespace(rows=1, passes=None),
        sparse_counts=[1],
        pcp_split=False,
        total_kv=80,
    )
    monkeypatch.setattr(backends, "build_batch_ids_device", lambda *a, **k: None)
    built = []
    builder._build_mla_chunk_meta_dcp = lambda batch: built.append("dcp") or "meta"
    builder._attach_kv_shuffled_prefill_meta = lambda *a: built.append("csr")
    builder._sparse_prefill_staged = {"": staged}
    attn_metadata = SimpleNamespace(
        has_cached=True,
        run_sparse=True,
        context_lens=None,
        total_kv=80,
        kv_indices=None,
        kv_indptr=None,
        max_seqlen_k=80,
        sparse_kv_last_page_lens=None,
    )
    batch = SimpleNamespace(scheduled_bs=1, cached_lens=np.array([64]))
    builder._finish_prefill_batch(batch, attn_metadata)
    assert done == ["indexer", "plan", "rows", "token csr"]
    assert built == []
