# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MLA_SPARSE_MTP_PLAN_REUSE (`TemplatePlans`) on the stand-ins of
test_sparse_mla_decode_plan; tests/gpu runs aiter's planner and decode."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from atom.utils import CpuGpuBuffer
from tests.model_ops import test_sparse_mla_decode_plan as _plan

runtime, setup = _plan.runtime, _plan.setup
templates = _plan.stub_aiter_mla.sparse_mtp_templates
UNSUPPORTED = SimpleNamespace(native=False, supported=True)


@pytest.mark.parametrize(
    "reuse, run, calls",
    [
        (False, [16, 16, 16], 4),
        (True, [16, 16, 12, 12, 16, 16, 7], 4),  # a row change plans again
        (True, ["off", 16, "on", 16, 16, "forget", 16], 4),
        (True, ["unsupported", 16, 16], 3),
        (True, ["no_rebuild", 16, 16], 3),
        (True, ["work_indptr", 16, 16, "reduce_final_map", 16], 3),  # reallocated
    ],
)
def test_the_template_is_kept_while_its_geometry_repeats(runtime, reuse, run, calls):
    runtime["SPARSE_MTP_PLAN_REUSE"] = reuse
    builder = setup(runtime, 16, 8)[0]
    var, other = builder.model_runner.forward_vars, False
    for action in run:
        if action in ("off", "on"):
            runtime["SPARSE_MTP_PLAN_REUSE"] = action == "on"
        elif action == "forget":
            runtime["sparse_mtp_templates"].forget()
        elif action == "unsupported":
            runtime["get_mla_decode_shape_support"] = lambda *a, **kw: UNSUPPORTED
            other = True
        elif action == "no_rebuild":
            other, builder.sparse_dcp_metadata_rebuild = True, False
        elif isinstance(action, str):
            var[f"sparse_mtp_{action}"] = var[f"sparse_mtp_{action}"].clone()
        else:
            out = builder._set_mla_persistent_worker_buffers_sparse_mtp(action)
            plan = out["sparse_dcp_decode_plan"]
            assert (plan is None) is other
            assert other or plan[0] == action == int(out["sparse_mtp_work_indptr"][-1])
            held = bool(runtime["sparse_mtp_templates"]._held)
            assert held is (runtime["SPARSE_MTP_PLAN_REUSE"] and not other)
    assert len(runtime["calls"]) == calls


def test_a_capture_forgets_the_templates_around_its_sparse_mtp_plan():
    cpu = {"dtype": torch.int32, "device": "cpu", "pin_memory": False}
    var = defaultdict(lambda: CpuGpuBuffer(9, **cpu), mtp_k=3)
    planned = []

    def plan(rows, graph_tokens=None):
        planned.append((rows, dict(templates._held)))
        templates.wrote((torch.zeros(1),), "geometry")  # a recorded, unrun plan
        return {}

    stubs = "_check_metadata_writable publish_capture_layout _attach_selection"
    stubs += " set_mla_persistent_worker_buffers _build_token_block_tables"
    stubs += " _decode_index_rows _mtp_index_rows"
    builder = object.__new__(_plan.stub_aiter_mla.AiterMLAMetadataBuilder)
    builder.__dict__.update(
        dict.fromkeys(stubs.split(), lambda *a, **kw: {}),
        model_runner=SimpleNamespace(forward_vars=var),
        is_sparse=True,
        dcp_world_size=1,
        _publishes_dcp_local_lens=False,
        _indexer_fp4=False,
        kv_format=None,
        dtype_q=torch.bfloat16,
        _sparse_verify_reads_dense_plan=True,
        _set_mla_persistent_worker_buffers_sparse_mtp=plan,
    )
    templates.wrote((torch.zeros(1),), "geometry")
    builder.build_for_cudagraph_capture(2)
    assert planned == [(8, {})] and not templates._held


def test_a_prefill_forgets_the_templates_first():
    templates.wrote((torch.zeros(1),), "geometry")
    builder = object.__new__(_plan.stub_aiter_mla.AiterMLAMetadataBuilder)
    with pytest.raises(AttributeError, match="has_cached"):
        builder._finish_prefill_batch(SimpleNamespace(), SimpleNamespace())
    assert not templates._held
