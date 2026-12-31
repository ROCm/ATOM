# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MLA_SPARSE_MTP_PLAN_REUSE: the target's sparse MTP verify template stays
in its buffers while the step's template geometry repeats (TemplatePlans).

The CPU tests run the production builder and layer bodies on the stand-ins of
test_sparse_mla_decode_plan; the GPU test (tests/gpu) runs aiter's planner and
decode.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from atom.utils import CpuGpuBuffer
from tests.model_ops import test_sparse_mla_decode_plan as _plan
from tests.model_ops.test_sparse_mla_decode_plan import WORK, selection, setup

# The decode-plan tests' fixture, shared rather than copied.
runtime = _plan.runtime

# The production module the builder's bodies read their globals from.
aiter_mla = _plan.stub_aiter_mla


def step(builder, md, tokens):
    """A decode step's sparse MTP plan, published on ``md`` as finish_decode does."""
    md.__dict__.update(builder._set_mla_persistent_worker_buffers_sparse_mtp(tokens))
    return md.sparse_dcp_decode_plan


@pytest.fixture
def reuse(runtime):
    runtime["SPARSE_MTP_PLAN_REUSE"] = True
    return runtime


def test_off_plans_every_step(runtime):
    builder, md, _ = setup(runtime, 16, 8)
    for _ in range(3):
        assert step(builder, md, 16) is not None
    assert len(runtime["calls"]) == 4
    assert not runtime["sparse_mtp_templates"]._held


def test_repeated_geometry_keeps_the_template(reuse):
    builder, md, _ = setup(reuse, 16, 8)
    plan = md.sparse_dcp_decode_plan
    for _ in range(3):
        assert step(builder, md, 16) == plan
        assert int(md.sparse_mtp_work_indptr[-1]) == plan[0]
    assert len(reuse["calls"]) == 1


# (tokens, selection seed): the batch's composition changes every step.
STEPS = ((16, 0), (16, 1), (16, 2), (12, 3), (12, 4), (16, 5))


def decode_steps(ns, steps):
    """Each step's outputs and plan after two layers over their own selections."""
    builder, md, layer = setup(ns, steps[0][0], 8)
    torch.manual_seed(3)
    q, kv = torch.randn(18, 64, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    seen = []
    for n, (tokens, seed) in enumerate(steps):
        if n:
            step(builder, md, tokens)
        for layer_seed in (seed, seed + 7):
            selection(md, tokens, layer_seed)
            out, lse = layer._forward_decode(q[:tokens], kv, md, return_lse=True)
        # A row without keys leaves o and the LSE unwritten (the DCP merge
        # drops it by its owned count).
        live = md.dcp_sparse_kv_indptr.diff() > 0
        seen.append(
            (
                out[live].clone(),
                lse[live].clone(),
                md.sparse_mtp_work_info_set.clone(),
                md.sparse_mtp_work_indptr.clone(),
            )
        )
    return seen


def test_reused_template_decodes_as_a_fresh_one(runtime):
    fresh = decode_steps(runtime, STEPS)
    assert len(runtime["calls"]) == len(STEPS)
    runtime["SPARSE_MTP_PLAN_REUSE"] = True
    reused = decode_steps(runtime, STEPS)
    # The first step and the two row changes.
    assert len(runtime["calls"]) == len(STEPS) + 3
    for want, got in zip(fresh, reused, strict=True):
        for a, b in zip(want, got, strict=True):
            assert torch.equal(a, b)


def test_row_change_plans_again(reuse):
    builder, md, _ = setup(reuse, 16, 8)
    for tokens in (12, 12, 16, 16, 7):
        plan = step(builder, md, tokens)
        assert plan[0] == tokens and int(md.sparse_mtp_work_indptr[-1]) == tokens
    assert len(reuse["calls"]) == 4


def test_switching_reuse_off_plans_and_drops_the_template(reuse):
    builder, md, _ = setup(reuse, 16, 8)
    reuse["SPARSE_MTP_PLAN_REUSE"] = False
    step(builder, md, 16)
    assert not reuse["sparse_mtp_templates"]._held
    reuse["SPARSE_MTP_PLAN_REUSE"] = True
    step(builder, md, 16)
    step(builder, md, 16)
    assert len(reuse["calls"]) == 3


@pytest.mark.parametrize("change", ["unsupported", "no_rebuild"])
def test_other_plans_plan_every_step_and_drop_the_template(reuse, change):
    """A plan over the step's key ranges, which a layer may also rebuild into
    the step's buffers, never stands in for the template."""
    builder, md, _ = setup(reuse, 16, 8)
    support = reuse["get_mla_decode_shape_support"]
    if change == "unsupported":
        reuse["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
            native=False, supported=True
        )
    else:
        builder.sparse_dcp_metadata_rebuild = False
    assert step(builder, md, 16) is None
    assert step(builder, md, 16) is None
    assert not reuse["sparse_mtp_templates"]._held
    reuse["get_mla_decode_shape_support"] = support
    builder.sparse_dcp_metadata_rebuild = True
    assert step(builder, md, 16) is not None
    assert len(reuse["calls"]) == 4


def test_forgotten_template_is_planned_again(reuse):
    builder, md, _ = setup(reuse, 16, 8)
    step(builder, md, 16)
    reuse["sparse_mtp_templates"].forget()
    step(builder, md, 16)
    step(builder, md, 16)
    assert len(reuse["calls"]) == 2


@pytest.mark.parametrize(
    "name",
    [f"sparse_mtp_{name}" for name in WORK]
    + ["sparse_cu_seqlens_q", "sparse_kv_last_page_lens"],
)
def test_reallocated_buffer_plans_again(reuse, name):
    builder, md, _ = setup(reuse, 16, 8)
    var = builder.model_runner.forward_vars
    if isinstance(var[name], SimpleNamespace):
        var[name] = SimpleNamespace(gpu=var[name].gpu.clone())
    else:
        var[name] = var[name].clone()
    step(builder, md, 16)
    step(builder, md, 16)
    assert len(reuse["calls"]) == 2


class _Stop(Exception):
    pass


def _held(templates):
    """A template the registry vouches for, as a planned step leaves it."""
    buffers = (torch.zeros(1),)
    templates.wrote(buffers, ("geometry",))
    assert templates.holds(buffers, ("geometry",))


def test_a_capture_forgets_the_templates_around_its_sparse_mtp_plan():
    """A capture may record the planner without running it: the registry is
    empty when it plans and after."""
    templates = aiter_mla.sparse_mtp_templates
    _held(templates)
    bs, mtp_k = 2, 3
    tokens = bs * (mtp_k + 1)
    var = {
        name: CpuGpuBuffer(
            tokens + 1, dtype=torch.int32, device="cpu", pin_memory=False
        )
        for name in (
            "slot_mapping",
            "positions",
            "context_lens",
            "cu_seqlens_q",
            "kv_indptr",
            "kv_indices",
            "kv_last_page_lens",
            "sparse_kv_indptr",
            "sparse_cu_seqlens_q",
            "sparse_kv_last_page_lens",
            "batch_id_per_q_token",
        )
    }
    var["block_tables"] = CpuGpuBuffer(
        bs, 2, dtype=torch.int32, device="cpu", pin_memory=False
    )
    var["mtp_k"] = mtp_k
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    builder.__dict__.update(
        model_runner=SimpleNamespace(forward_vars=var),
        is_sparse=True,
        dcp_world_size=1,
        _publishes_dcp_local_lens=False,
        _indexer_fp4=False,
        kv_format=None,
        dtype_q=torch.bfloat16,
        _sparse_verify_reads_dense_plan=True,
    )
    planned = []

    def plan(rows, graph_tokens=None):
        planned.append((rows, dict(templates._held)))
        _held(templates)  # what a recorded, unrun plan would leave
        return {}

    for name in (
        "_check_metadata_writable",
        "publish_capture_layout",
        "set_mla_persistent_worker_buffers",
        "_build_token_block_tables",
        "_attach_selection",
        "_decode_index_rows",
        "_mtp_index_rows",
    ):
        setattr(builder, name, lambda *a, **kw: {})
    builder._set_mla_persistent_worker_buffers_sparse_mtp = plan
    builder.build_for_cudagraph_capture(bs)
    assert planned == [(tokens, {})]
    assert not templates._held


def test_a_prefill_forgets_the_templates_first(monkeypatch):
    """A prefill step's plans reuse the sparse_mtp_ buffers' memory: the
    registry is empty before anything else of the step runs."""
    templates = aiter_mla.sparse_mtp_templates
    _held(templates)
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    seen = []

    def base(self, batch, attn_metadata, prefix=""):
        seen.append(dict(templates._held))
        raise _Stop

    parent = next(
        cls for cls in type(builder).__mro__[1:] if "_finish_prefill_batch" in vars(cls)
    )
    monkeypatch.setattr(parent, "_finish_prefill_batch", base)
    with pytest.raises(_Stop):
        builder._finish_prefill_batch(SimpleNamespace(), SimpleNamespace())
    assert seen == [{}]
