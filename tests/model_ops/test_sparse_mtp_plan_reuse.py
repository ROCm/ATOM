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

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.model_ops import test_sparse_mla_decode_plan as _plan
from tests.model_ops.test_sparse_mla_decode_plan import WORK, selection, setup

# The decode-plan tests' fixture, shared rather than copied.
runtime = _plan.runtime

ROOT = Path(__file__).parents[2]
AITER_MLA = "atom/model_ops/attentions/aiter_mla.py"
ATTENTION_MLA = "atom/model_ops/attention_mla.py"


def step(builder, md, tokens):
    """A decode step's sparse MTP plan, published on ``md`` as finish_decode does."""
    md.__dict__.update(builder._set_mla_persistent_worker_buffers_sparse_mtp(tokens))
    return md.sparse_dcp_decode_plan


@pytest.fixture
def reuse(runtime):
    runtime["envs"].ATOM_MLA_SPARSE_MTP_PLAN_REUSE = True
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
    runtime["envs"].ATOM_MLA_SPARSE_MTP_PLAN_REUSE = True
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
    reuse["envs"].ATOM_MLA_SPARSE_MTP_PLAN_REUSE = False
    step(builder, md, 16)
    assert not reuse["sparse_mtp_templates"]._held
    reuse["envs"].ATOM_MLA_SPARSE_MTP_PLAN_REUSE = True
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


def function(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    (node,) = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    return node


def names(node):
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]


def test_the_layer_patch_reads_batch_idx_and_writes_only_the_kv_range():
    """TemplatePlans: `_patch_work_kv_ranges` reads an item's batch_idx
    (MlaWorkInfo field 0) and the item count, and writes kv_start and kv_end
    (fields 4, 5) alone, so patching a reused template equals patching a fresh
    one. A patch that writes another field must make the builder plan again
    (forget sparse_mtp_templates)."""
    fn = function("atom/model_ops/sparse_mla_work_plan.py", "_patch_work_kv_ranges")
    plan, count = "work_info", "items"
    (address,) = [
        n for n in ast.walk(fn) if isinstance(n, ast.Assign) and plan in names(n.value)
    ]
    assert names(fn).count(plan) == 1
    assert ast.unparse(address.value) == f"{plan} + item * 8"
    (target,) = address.targets
    info = target.id
    accesses, covered = [], {info: 0, count: 0}
    for call in ast.walk(fn):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        for name in covered:
            if name in names(call.args[0]):
                accesses.append((ast.unparse(call.func), ast.unparse(call.args[0])))
                covered[name] += names(call.args[0]).count(name)
    for name, n in covered.items():
        assert names(fn).count(name) == n + (name == info), f"{name} escapes its loads"
    assert sorted(accesses) == sorted(
        [
            ("tl.load", count),
            ("tl.load", info),
            ("tl.store", f"{info} + 4"),
            ("tl.store", f"{info} + 5"),
        ]
    )


WRITERS = {
    "get_mla_metadata_v1",
    "decode_update_mla_metadata_v1",
    "patch_work_kv_ranges",
    "plan_whole_rows",
}


def plan_writers(path):
    """(innermost function, callee) of every MLA work-plan write in ``path``."""
    found, stack = set(), []

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def visit_Call(self, node):
            func = node.func
            callee = getattr(func, "attr", getattr(func, "id", None))
            if callee in WRITERS:
                found.add((stack[-1], callee))
            self.generic_visit(node)

    Visitor().visit(ast.parse((ROOT / path).read_text(encoding="utf-8")))
    return found


@pytest.mark.parametrize(
    "path,expected",
    [
        (
            AITER_MLA,
            {
                (
                    "_set_mla_persistent_worker_buffers_sparse_mtp",
                    "get_mla_metadata_v1",
                ),
                ("set_mla_persistent_worker_buffers", "decode_update_mla_metadata_v1"),
                ("set_mla_persistent_worker_buffers", "get_mla_metadata_v1"),
                ("_sparse_prefill_work_plan", "get_mla_metadata_v1"),
            },
        ),
        (
            ATTENTION_MLA,
            {
                ("_forward_prefill_mla", "patch_work_kv_ranges"),
                ("_rebuild_sparse_dcp_persistent_metadata", "get_mla_metadata_v1"),
                ("_sparse_dcp_decode_work_buffers", "patch_work_kv_ranges"),
            },
        ),
    ],
)
def test_mla_work_plan_writers_are_the_known_ones(path, expected):
    """A new or moved work-plan writer here: if it can write the sparse_mtp_
    buffers, it must forget sparse_mtp_templates (TemplatePlans) or meet the
    patch contract above. Then update this list."""
    assert plan_writers(path) == expected


def neighbours(fn, callee):
    """The statements before and after the one calling ``callee``."""
    for node in ast.walk(fn):
        for field in ("body", "orelse"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for i, stmt in enumerate(body):
                if isinstance(stmt, (ast.Assign, ast.Expr)) and callee in ast.unparse(
                    stmt
                ):
                    after = body[i + 1] if i + 1 < len(body) else None
                    return body[i - 1] if i else None, stmt, after
    raise AssertionError(f"{fn.name} does not call {callee}")


def test_capture_and_prefill_forget_the_templates():
    forget = "sparse_mtp_templates.forget()"
    sparse_mtp = "_set_mla_persistent_worker_buffers_sparse_mtp"
    # A capture may record the planner without running it.
    before, _, after = neighbours(
        function(AITER_MLA, "build_for_cudagraph_capture"), sparse_mtp
    )
    assert [s and ast.unparse(s) for s in (before, after)] == [forget, forget]
    prefill = function(AITER_MLA, "_finish_prefill_batch")
    assert ast.unparse(prefill.body[0]) == forget
