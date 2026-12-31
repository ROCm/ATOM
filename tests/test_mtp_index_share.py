# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for MTP draft index_share_for_mtp_iteration helpers.

The skip tests run the real ``DeepSeekMultiTokenPredictor.set_skip_topk`` and
``DeepSeekMTP.runs_eager`` over stand-in layers, and the real
``EagleProposer._warmup_draft_graphs``, ``_step_warmup_inputs`` and
``_propose`` around them. On a host
without a usable AITER (the CPU job) the modules load against its stand-ins.
"""

from __future__ import annotations

import contextlib
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    """The modules under test, kept for the module's tests; on a host without
    a usable AITER (the CPU job) against its stand-ins."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            aiter_mla=load("atom.model_ops.attentions.aiter_mla"),
            deepseek_mtp=load("atom.models.deepseek_mtp"),
            eagle_proposer=load("atom.spec_decode.eagle_proposer"),
        )


class _FakeMlaAttn:
    def __init__(self, buf: torch.Tensor):
        self.sparse_kv_indices_buffer = buf


class _FakeSelfAttn:
    def __init__(self, *, has_indexer: bool, buf: torch.Tensor):
        self.skip_topk = False
        self.indexer = object() if has_indexer else None
        self.mla_attn = _FakeMlaAttn(buf)


class _FakeMtpBlock:
    def __init__(self, self_attn: _FakeSelfAttn):
        self.self_attn = self_attn


class _FakeLayer:
    def __init__(self, self_attn: _FakeSelfAttn):
        self.mtp_block = _FakeMtpBlock(self_attn)


def _predictor(m, layers: dict[str, Any]) -> SimpleNamespace:
    """A stand-in predictor running the real
    ``DeepSeekMultiTokenPredictor.set_skip_topk`` over ``layers``."""
    predictor = SimpleNamespace(layers=layers)
    predictor.set_skip_topk = MethodType(
        m.deepseek_mtp.DeepSeekMultiTokenPredictor.set_skip_topk, predictor
    )
    return predictor


def test_set_skip_topk_only_layers_with_indexer(m):
    buf0 = torch.zeros(4, 8, dtype=torch.int32)
    buf1 = torch.zeros(4, 8, dtype=torch.int32)
    layers = {
        "80": _FakeLayer(_FakeSelfAttn(has_indexer=True, buf=buf0)),
        "81": _FakeLayer(_FakeSelfAttn(has_indexer=False, buf=buf1)),
    }

    assert _predictor(m, layers).set_skip_topk(True) is True

    assert layers["80"].mtp_block.self_attn.skip_topk is True
    assert layers["81"].mtp_block.self_attn.skip_topk is False


def _layer(kind: str) -> Any:
    """``indexer``: a sparse MTP layer; ``dense``: no indexer; ``bare``: no
    ``mtp_block`` at all."""
    if kind == "bare":
        return SimpleNamespace()
    buf = torch.zeros(1, dtype=torch.int32)
    return _FakeLayer(_FakeSelfAttn(has_indexer=kind == "indexer", buf=buf))


def _compiled_draft(m, layers: dict[str, Any]) -> tuple[Any, list[str]]:
    """A ``DeepSeekMTP`` behind its real ``support_torch_compile`` dispatcher,
    with compiled code in place, recording which path each call took. Its
    forward hands back the hidden states it was given."""
    ran: list[str] = []
    mtp = object.__new__(m.deepseek_mtp.DeepSeekMTP)
    torch.nn.Module.__init__(mtp)
    mtp.model = _predictor(m, layers)
    mtp.do_not_compile = False
    mtp.compiled_codes = [object()]
    mtp.use_custom_dispatcher = True
    mtp.dispatch_to_code = lambda _: ran.append("compiled") or contextlib.nullcontext()
    mtp.forward = lambda **kw: ran.append("forward") or kw["hidden_states"]
    return mtp, ran


@pytest.mark.parametrize(
    "kinds",
    [
        ("indexer",),
        ("dense",),
        ("bare",),
        ("indexer", "dense"),
        ("dense", "indexer"),
        ("bare", "indexer"),
    ],
)
def test_the_draft_runs_eager_exactly_while_a_layer_skips_topk(m, kinds):
    """The compiled draft was traced with ``skip_topk`` off and is replayed
    without guards, so ``runs_eager`` must equal "some MTP layer skips": steps
    1+ (skip on) take the eager forward, step 0 and ``compute_draft_kv`` (skip
    off) the compiled code. A model with no indexer layer never goes eager."""
    layers = {str(80 + i): _layer(kind) for i, kind in enumerate(kinds)}
    attns = [
        layer.mtp_block.self_attn
        for layer in layers.values()
        if hasattr(layer, "mtp_block")
    ]
    mtp, ran = _compiled_draft(m, layers)
    assert mtp.runs_eager() is False  # before any toggle

    for skip in (True, False, True, False):
        mtp.set_skip_topk(skip)
        skipping = any(attn.skip_topk for attn in attns)
        assert skipping is (skip and "indexer" in kinds)
        assert mtp.runs_eager() is skipping

        ran.clear()
        mtp(input_ids=None, positions=None, hidden_states=None)
        assert ran == (["forward"] if skipping else ["compiled", "forward"])


def _sharing_proposer(m, mtp, *, mtp_k=2):
    """An ``EagleProposer`` sharing step 0's index selection, with what its
    ``_warmup_draft_graphs`` and ``_propose`` read on a one-sequence decode
    (no declared step graph, no flat KV indices, no PCP)."""
    p = object.__new__(m.eagle_proposer.EagleProposer)
    p.share_mtp_indices = True
    p.model = mtp
    p.mtp_k = mtp_k
    p.step = None
    p._reuse_step_buffers = False
    p._draft_returns_head_input = False
    p.runner = SimpleNamespace(
        forward_vars={"batch_info": SimpleNamespace(gpu=torch.zeros(2))},
        attn_metadata_builder=SimpleNamespace(compact_topk_indices=lambda rows: None),
    )
    p.aux_for = lambda hidden: None
    p._publish_draft_shape = lambda *args, **kwargs: None
    p._enter_decode_metadata = lambda bs, running_bs, positions, *_, **__: (
        1,
        positions,
    )
    p._advance_decode_metadata = lambda *args, **kwargs: {}
    return p


def _propose(m, monkeypatch, p):
    context = SimpleNamespace(
        scheduled_bs=1, scheduled_tokens=3, running_bs=1, is_prefill=False
    )
    monkeypatch.setattr(
        m.eagle_proposer,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=context, attn_metadata=SimpleNamespace(slot_mapping=None)
        ),
    )
    monkeypatch.setattr(
        m.eagle_proposer, "_pcp_active_for_draft_model", lambda _: False
    )
    return p._propose(
        torch.tensor([1, 2, 3]),
        torch.arange(3),
        torch.randn(3, 4),
        torch.zeros(1, dtype=torch.int32),
        torch.tensor([9]),
        torch.tensor([2]),
    )


def test_a_propose_skips_topk_on_steps_1_plus_only(m, monkeypatch):
    """Step 0 runs the indexer (the compiled code), step 1 reuses its selection
    (the eager forward), and the skip is off again once the draft loop ends:
    ``compute_draft_kv``'s draft pass, next, must run the indexer."""
    attn = _layer("indexer")
    mtp, ran = _compiled_draft(m, {"80": attn})
    mtp.compute_draft_ids = lambda hidden, out: out.fill_(5)
    p = _sharing_proposer(m, mtp)

    draft = _propose(m, monkeypatch, p)

    assert draft.tolist() == [[5, 5]]
    assert ran == ["compiled", "forward", "forward"]
    assert attn.mtp_block.self_attn.skip_topk is False
    assert mtp.runs_eager() is False


def test_a_failed_propose_leaves_the_skip_off(m, monkeypatch):
    attn = _layer("indexer")
    mtp, _ = _compiled_draft(m, {"80": attn})
    mtp.compute_draft_ids = lambda hidden, out: out.fill_(5)

    def forward(**kw):
        if mtp.topk_skipped:
            raise RuntimeError("step 1")
        return kw["hidden_states"]

    mtp.forward = forward
    p = _sharing_proposer(m, mtp)

    with pytest.raises(RuntimeError, match="step 1"):
        _propose(m, monkeypatch, p)

    assert attn.mtp_block.self_attn.skip_topk is False
    assert mtp.runs_eager() is False


@pytest.mark.parametrize("fails", [False, True])
def test_the_skip_is_off_after_the_draft_graph_warmup(m, monkeypatch, fails):
    """The warmup records steps 1+ with the skip on (`_step_warmup_inputs`);
    the step 0 and ``compute_draft_kv`` passes after it run the indexer."""
    attn = _layer("indexer")
    mtp, _ = _compiled_draft(m, {"80": attn})
    p = _sharing_proposer(m, mtp)
    p.runner.forward_vars = {}

    def warm(self, build_context, end_trace=None):
        self.model.set_skip_topk(True)  # as `_step_warmup_inputs`
        assert self.model.runs_eager()
        if fails:
            raise RuntimeError("warmup")

    monkeypatch.setattr(m.eagle_proposer.Drafter, "_warmup_draft_graphs", warm)

    with pytest.raises(RuntimeError) if fails else contextlib.nullcontext():
        p._warmup_draft_graphs(lambda **kwargs: None)

    assert attn.mtp_block.self_attn.skip_topk is False
    assert mtp.runs_eager() is False


def test_the_draft_graph_warmup_records_steps_1_plus_skipping_topk(m, monkeypatch):
    """The real `_step_warmup_inputs` turns the skip on before steps 1+ are
    captured, with the selection step 0 leaves (`compact_topk_indices`), so
    the draft graph records the eager forward that reuses it rather than the
    compiled code traced with the skip off."""
    attn = _layer("indexer")
    mtp, ran = _compiled_draft(m, {"80": attn})
    p = _sharing_proposer(m, mtp)
    p.device = torch.device("cpu")
    compacted = []
    p.runner.attn_metadata_builder.compact_topk_indices = compacted.append
    monkeypatch.setattr(
        m.eagle_proposer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=SimpleNamespace(context_lens=torch.tensor([7, 9]))
        ),
    )
    positions = torch.zeros(2, dtype=torch.int64)

    p._step_warmup_inputs(2, positions=positions)

    assert mtp.runs_eager() is True
    assert attn.mtp_block.self_attn.skip_topk is True
    (rows,) = compacted
    assert rows.tolist() == [0, 0]

    mtp(input_ids=None, positions=positions, hidden_states=None)
    assert ran == ["forward"]


def test_compact_topk_indices_packs_the_rows_to_the_front(m, monkeypatch):
    """A sparse step 0 hands its last-token rows to `pack_row_selections`
    (tested on GPU in test_selection_pack) over the step's indptr and the
    shared buffer, and copies what it packed back to the front of both."""
    aiter_mla = m.aiter_mla
    monkeypatch.setattr(
        aiter_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_prefill=False), attn_metadata=None
        ),
    )
    calls = []

    def pack(rows, indptr, indices, out_indptr, out_indices, width):
        calls.append((rows, indptr, indices, width))
        out_indptr[:3] = torch.tensor([0, 5, 9])
        out_indices[: 2 * width] = torch.arange(100, 100 + 2 * width)

    monkeypatch.setattr(aiter_mla, "pack_row_selections", pack)
    indptr = torch.zeros(8, dtype=torch.int32)
    buf = torch.zeros(100, dtype=torch.int32)
    builder = aiter_mla.AiterMLAMetadataBuilder.__new__(
        aiter_mla.AiterMLAMetadataBuilder
    )
    builder.model_runner = SimpleNamespace(
        forward_vars={"sparse_kv_indptr": SimpleNamespace(gpu=indptr)}
    )
    builder._sparse_kv_indices_gpu = buf
    builder._packed_indptr = torch.zeros(5, dtype=torch.int32)
    builder._packed_indices = torch.zeros(32, dtype=torch.int32)
    builder.index_topk_out = 8
    rows = torch.tensor([1, 3])

    builder.compact_topk_indices(rows)

    ((rows_in, indptr_in, indices_in, width),) = calls
    assert rows_in is rows and indptr_in is indptr and indices_in is buf
    assert width == 8
    assert indptr[:3].tolist() == [0, 5, 9]
    assert buf[:16].tolist() == list(range(100, 116))


def test_compact_topk_indices_after_a_dense_prefill_selects_every_key(m, monkeypatch):
    """A prefill run dense selected nothing, because top-k would take every
    key: the selection is each sequence's whole context (a row past
    `scheduled_bs` none),
    laid out from the block tables at the indptr it is packed by."""
    aiter_mla = m.aiter_mla
    block_tables = torch.arange(12, dtype=torch.int32).reshape(3, 4)
    attn_metadata = SimpleNamespace(
        run_sparse=False,
        context_lens=torch.tensor([5, 3, 0], dtype=torch.int32),
        block_tables=block_tables,
        max_seqlen_k=5,
    )
    monkeypatch.setattr(
        aiter_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_prefill=True), attn_metadata=attn_metadata
        ),
    )
    laid_out = []
    monkeypatch.setattr(
        aiter_mla,
        "kv_indices_generate_triton",
        lambda *args: laid_out.append(args),
    )
    indptr = torch.full((8,), 99, dtype=torch.int32)
    buf = torch.empty(64, dtype=torch.int32)
    builder = aiter_mla.AiterMLAMetadataBuilder.__new__(
        aiter_mla.AiterMLAMetadataBuilder
    )
    builder.model_runner = SimpleNamespace(
        forward_vars={"sparse_kv_indptr": SimpleNamespace(gpu=indptr)}
    )
    builder._sparse_kv_indices_gpu = buf
    builder.index_topk = 4
    builder.block_ratio = 1

    builder.compact_topk_indices(torch.tensor([4, 7, 0]))

    # Clamped at top-k, as the prefill's own sparse counts are.
    assert indptr[:4].tolist() == [0, 4, 7, 7]
    ((tables, out, packed_indptr, ratio, max_k),) = laid_out
    assert tables.data_ptr() == block_tables.data_ptr() and out is buf
    assert packed_indptr.tolist() == [0, 4, 7, 7] and (ratio, max_k) == (1, 5)


@pytest.mark.parametrize(
    "method,index_share,index_topk,has_api,dcp,pcp,expected",
    [
        ("mtp", True, 2048, True, 1, 1, True),
        ("mtp", False, 2048, True, 1, 1, False),
        ("eagle3", True, 2048, True, 1, 1, False),
        ("mtp", True, None, True, 1, 1, False),
        ("mtp", True, 2048, False, 1, 1, False),
        ("mtp", True, 2048, True, 2, 1, False),
        ("mtp", True, 2048, True, 1, 2, False),
    ],
)
def test_share_mtp_indices_gate(
    m, monkeypatch, method, index_share, index_topk, has_api, dcp, pcp, expected
):
    eagle_proposer = m.eagle_proposer
    draft_hf = SimpleNamespace(index_share_for_mtp_iteration=index_share)
    if index_topk is not None:
        draft_hf.index_topk = index_topk
    draft_model = (
        SimpleNamespace(set_skip_topk=lambda _: None) if has_api else SimpleNamespace()
    )

    def drafter_init(self, atom_config, device, runner):
        self.speculative_config = SimpleNamespace(
            method=method, draft_model_hf_config=draft_hf
        )
        self.model = draft_model

    monkeypatch.setattr(eagle_proposer.Drafter, "__init__", drafter_init)
    monkeypatch.setattr(eagle_proposer, "get_dcp_world_size", lambda: dcp)
    monkeypatch.setattr(eagle_proposer, "get_pcp_world_size", lambda: pcp)
    proposer = eagle_proposer.EagleProposer(None, None, None)
    assert proposer.share_mtp_indices is expected
