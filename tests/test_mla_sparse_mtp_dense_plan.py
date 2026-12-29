# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sparse MTP verify step plans the per-token `sparse_mtp_` work its sparse
layers read; the dense plan next to it is read only by a dense MLA layer
decoding under the target's metadata. Main's rule (#4794) leaves it unplanned
when no dense MLA layer decodes on the persistent kernel; a block drafter's
dense layer (DSpark) counts there. With ATOM_MLA_SKIP_UNREAD_DENSE_PLAN (off by
default; the Kimi-K3.1 recipe sets it) the builder also leaves it unplanned when
no target layer and no non-block drafter layer is dense.
"""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module", autouse=True)
def _modules():
    """The builder's modules: AITER's stand-ins on the CPU job."""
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


def _dspark():
    return SimpleNamespace(is_block_drafter=True, model=_model(False))


def _runner(model, drafter=None):
    runner = SimpleNamespace(model=model)
    if drafter is not None:
        runner.drafter = drafter
    return runner


def _finish(monkeypatch, runner, is_dummy_run=False, reads_dense=True):
    """``reads_dense`` is main's rule (#4794, `_sparse_verify_reads_dense_plan`):
    whether a dense MLA layer decodes on the persistent kernel at all. DSpark's
    dense layer counts there, so it is True for every case below."""
    monkeypatch.setattr(
        backends.CommonAttentionBuilder, "finish_decode", lambda *a: None
    )
    monkeypatch.setattr(aiter_mla, "kv_indices_generate_triton", lambda *a: None)
    builder = aiter_mla.AiterMLAMetadataBuilder.__new__(
        aiter_mla.AiterMLAMetadataBuilder
    )
    builder.model_runner = runner
    builder.is_sparse = True
    builder.block_ratio = 1
    built = []
    builder._attach_selection = lambda md: None
    builder.__dict__["_sparse_verify_reads_dense_plan"] = reads_dense
    builder.set_mla_persistent_worker_buffers = lambda bs, q, build=True: (
        built.append(("dense" if build else "unplanned", bs, q))
        or {"work_indptr": "dense" if build else "unplanned"}
    )
    builder._set_mla_persistent_worker_buffers_sparse_mtp = lambda tokens, graph=None: (
        built.append(("sparse", tokens)) or {"sparse_mtp_work_indptr": "sparse"}
    )
    builder._build_token_block_tables = lambda *a: None
    builder._decode_index_rows = lambda *a: None
    builder._mtp_index_rows = lambda rows: None
    batch = SimpleNamespace(
        total_seqs_num_decode=3,
        total_tokens_num_decode=15,
        total_tokens_num=15,
        is_dummy_run=is_dummy_run,
    )
    md = SimpleNamespace(
        block_tables=None,
        kv_indices=None,
        kv_indptr=None,
        max_seqlen_k=0,
        work_indptr=None,
    )
    builder.finish_decode(batch, md, 4, 20, 5)
    return built, md


def test_kimi_k3_dspark_skips_it(monkeypatch):
    """K3.1: every target MLA layer is sparse; DSpark plans its own block."""
    monkeypatch.setattr(aiter_mla, "SKIP_UNREAD_DENSE_PLAN", True)
    built, md = _finish(monkeypatch, _runner(_model(True, True), _dspark()))
    assert built == [("unplanned", 4, 5), ("sparse", 15)]
    assert md.work_indptr == "unplanned"
    assert md.sparse_mtp_work_indptr == "sparse"


@pytest.mark.parametrize("flag", [None, "0"])
def test_switched_off_the_dense_plan_is_built(monkeypatch, flag):
    """Off by default, as with the switch set to 0."""
    if flag is None:
        monkeypatch.delenv("ATOM_MLA_SKIP_UNREAD_DENSE_PLAN", raising=False)
    else:
        monkeypatch.setenv("ATOM_MLA_SKIP_UNREAD_DENSE_PLAN", flag)
    from atom.utils import envs

    monkeypatch.setattr(
        aiter_mla, "SKIP_UNREAD_DENSE_PLAN", envs.ATOM_MLA_SKIP_UNREAD_DENSE_PLAN
    )
    built, md = _finish(monkeypatch, _runner(_model(True, True), _dspark()))
    assert built == [("dense", 4, 5), ("sparse", 15)]
    assert md.work_indptr == "dense"


def test_a_dummy_run_still_builds_it(monkeypatch):
    monkeypatch.setattr(aiter_mla, "SKIP_UNREAD_DENSE_PLAN", True)
    runner = _runner(_model(True, True), _dspark())
    built, _ = _finish(monkeypatch, runner, is_dummy_run=True)
    assert built == [("dense", 4, 5), ("sparse", 15)]


def _dense_reader(kind):
    if kind == "dense target layer":
        return _runner(_model(True, False), _dspark())
    if kind == "dense non-block drafter":
        drafter = SimpleNamespace(is_block_drafter=False, model=_model(False))
        return _runner(_model(True), drafter)
    return _runner(torch.nn.Linear(2, 2), _dspark())  # no MLA layer


@pytest.mark.parametrize(
    "kind", ["dense target layer", "dense non-block drafter", "no MLA layer"]
)
def test_a_dense_reader_keeps_it(monkeypatch, kind):
    monkeypatch.setattr(aiter_mla, "SKIP_UNREAD_DENSE_PLAN", True)
    built, md = _finish(monkeypatch, _dense_reader(kind))
    assert built == [("dense", 4, 5), ("sparse", 15)]
    assert md.work_indptr == "dense"


def test_both_verify_plan_switches_default_off(monkeypatch):
    """Generic switches: the Kimi-K3.1 recipe turns them on."""
    from atom.utils import envs

    for name in ("ATOM_MLA_SKIP_UNREAD_DENSE_PLAN", "ATOM_MLA_SPARSE_MTP_PLAN_REUSE"):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is False


@pytest.mark.parametrize("flag", ["0", "1"])
@pytest.mark.parametrize("name", ["SKIP_UNREAD_DENSE_PLAN", "SPARSE_MTP_PLAN_REUSE"])
def test_the_builder_module_reads_each_switch_at_import(monkeypatch, name, flag):
    """The tests above set the module constants directly; this one imports the
    builder's module afresh under the switch and reads the constant back."""
    monkeypatch.setenv(f"ATOM_MLA_{name}", flag)
    probe = f"{aiter_mla.__package__}._aiter_mla_switch_probe"
    spec = importlib.util.spec_from_file_location(probe, aiter_mla.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, probe, module)
    spec.loader.exec_module(module)
    assert getattr(module, name) is (flag == "1")
