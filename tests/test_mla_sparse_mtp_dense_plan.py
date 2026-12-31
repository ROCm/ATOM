# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sparse MTP verify step plans the per-token `sparse_mtp_` work its sparse
layers read; the dense plan next to it is read only by a dense MLA layer that
decodes on the persistent kernel under the target's metadata
(`_sparse_verify_reads_dense_plan`, #4794). A block drafter (DSpark) plans its
own block, so its dense layer is no reader; a dummy run takes a step's answer.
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
    """An MLA layer that decodes on the persistent kernel."""
    impl = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(impl)
    impl.is_sparse_mla = sparse
    impl.decode_is_persistent = lambda: True
    return impl


def _model(*sparse: bool) -> torch.nn.Module:
    return torch.nn.ModuleList([_mla(s) for s in sparse])


def _dspark():
    return SimpleNamespace(is_block_drafter=True, model=_model(False))


def _runner(model, drafter=None):
    """A runner whose `static_forward_context` holds every MLA layer of the
    target and the drafter, as the models register them."""
    models = [model] if drafter is None else [model, drafter.model]
    layers = [
        m for model in models for m in model.modules() if hasattr(m, "is_sparse_mla")
    ]
    sfc = {
        f"layers.{i}.attn": SimpleNamespace(impl=impl) for i, impl in enumerate(layers)
    }
    runner = SimpleNamespace(
        model=model,
        config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=sfc)
        ),
    )
    if drafter is not None:
        runner.drafter = drafter
    return runner


def _finish(monkeypatch, runner, is_dummy_run=False):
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


@pytest.mark.parametrize("is_dummy_run", [False, True])
def test_kimi_k3_dspark_skips_it(monkeypatch, is_dummy_run):
    """K3.1: every target MLA layer is sparse; DSpark plans its own block."""
    runner = _runner(_model(True, True), _dspark())
    built, md = _finish(monkeypatch, runner, is_dummy_run)
    assert built == [("unplanned", 4, 5), ("sparse", 15)]
    assert md.work_indptr == "unplanned"
    assert md.sparse_mtp_work_indptr == "sparse"


def _dense_reader(kind):
    if kind == "dense target layer":
        return _runner(_model(True, False), _dspark())
    drafter = SimpleNamespace(is_block_drafter=False, model=_model(False))
    return _runner(_model(True), drafter)


@pytest.mark.parametrize("kind", ["dense target layer", "dense non-block drafter"])
def test_a_dense_reader_keeps_it(monkeypatch, kind):
    built, md = _finish(monkeypatch, _dense_reader(kind))
    assert built == [("dense", 4, 5), ("sparse", 15)]
    assert md.work_indptr == "dense"


def test_the_plan_reuse_switch_defaults_off(monkeypatch):
    """A generic switch: the Kimi-K3.1 recipe turns it on."""
    from atom.utils import envs

    monkeypatch.delenv("ATOM_MLA_SPARSE_MTP_PLAN_REUSE", raising=False)
    assert envs.ATOM_MLA_SPARSE_MTP_PLAN_REUSE is False


@pytest.mark.parametrize("flag", ["0", "1"])
def test_the_builder_module_reads_the_switch_at_import(monkeypatch, flag):
    """The other tests set the module constant directly; this one imports the
    builder's module afresh under the switch and reads the constant back."""
    monkeypatch.setenv("ATOM_MLA_SPARSE_MTP_PLAN_REUSE", flag)
    probe = f"{aiter_mla.__package__}._aiter_mla_switch_probe"
    spec = importlib.util.spec_from_file_location(probe, aiter_mla.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, probe, module)
    spec.loader.exec_module(module)
    assert module.SPARSE_MTP_PLAN_REUSE is (flag == "1")
