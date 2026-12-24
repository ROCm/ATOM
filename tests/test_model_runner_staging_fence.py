# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Source-level contracts for ModelRunner's staging-buffer lifetime.

Importing ModelRunner pulls in the GPU attention stack.  These tests inspect
the method AST instead so they remain part of the non-GPU pre-checkin suite.
"""

from __future__ import annotations

import ast
from pathlib import Path

MODEL_RUNNER = Path(__file__).resolve().parents[1] / "atom/model_engine/model_runner.py"
EAGLE_PROPOSER = (
    Path(__file__).resolve().parents[1] / "atom/spec_decode/eagle_proposer.py"
)


def _method(
    name: str,
    *,
    path: Path = MODEL_RUNNER,
    class_name: str = "ModelRunner",
) -> ast.FunctionDef:
    module = ast.parse(path.read_text())
    owner = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _attribute_calls(method: ast.FunctionDef, attribute: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
    ]


def _processor_flags(method: ast.FunctionDef) -> set[str]:
    """Names this method reads off ``self.tokenID_processor``."""
    return {
        node.attr
        for node in ast.walk(method)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "tokenID_processor"
    }


def _parent_map(root: ast.AST) -> dict[ast.AST, ast.AST]:
    return {
        child: parent
        for parent in ast.walk(root)
        for child in ast.iter_child_nodes(parent)
    }


def _is_below_dummy_guard(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.If) and "is_dummy_run" in ast.unparse(node.test):
            return True
    return False


def test_dummy_forward_participates_in_staging_lifetime():
    """DP-sync dummies must protect the buffers that they upload and reuse.

    An idle DP replica executes a dummy while its peer handles a real batch.
    The dummy uses the same pinned ``forward_vars`` and returns without a host
    synchronization.  Skipping either side of the lifetime protocol lets the
    following forward overwrite a still-copying dummy source buffer.
    """
    method = _method("forward")
    parents = _parent_map(method)
    expected_counts = {
        "_advance_forward_vars": 1,
        "_gate_staging_reuse": 1,
        "_mark_staging_h2d_enqueued": 1,
        "_record_forward_vars_event": 2,
    }

    calls_by_name = {name: _attribute_calls(method, name) for name in expected_counts}
    assert {
        name: len(calls) for name, calls in calls_by_name.items()
    } == expected_counts
    assert all(
        not _is_below_dummy_guard(call, parents)
        for calls in calls_by_name.values()
        for call in calls
    )

    prepare_model = _attribute_calls(method, "prepare_model")
    run_model = _attribute_calls(method, "run_model")
    assert len(prepare_model) == len(run_model) == 1
    assert (
        calls_by_name["_gate_staging_reuse"][0].lineno
        < prepare_model[0].lineno
        < calls_by_name["_mark_staging_h2d_enqueued"][0].lineno
        < run_model[0].lineno
    )


def test_output_less_forward_gathers_routes_before_the_aligning_propose():
    """The aligning propose rewrites this forward's slot_mapping in place, so
    the routes of a pure middle chunk must be gathered ahead of it."""
    method = _method("forward")
    (gather,) = _attribute_calls(method, "_gather_routed_experts_step")
    (align,) = [
        call
        for call in _attribute_calls(method, "propose_draft_token_ids")
        if any(kw.arg == "align_only" for kw in call.keywords)
    ]
    assert gather.lineno < align.lineno


def test_postprocess_gathers_routes_before_the_event_the_token_copy_waits_on():
    """The token copy waits on `forward_done_event`; a gather queued after its
    record would race the copy that carries its rows to the host."""
    method = _method("postprocess")
    (gather,) = _attribute_calls(method, "_gather_routed_experts_step")
    records = [
        call
        for call in ast.walk(method)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "record"
        and isinstance(call.func.value, ast.Attribute)
        and call.func.value.attr == "forward_done_event"
    ]
    assert len(records) == 1
    assert gather.lineno < records[0].lineno


def test_draft_lockstep_reads_pipeline_parallel_not_deferred_output():
    """Only PP may be excluded from DP draft lockstep, and only by name.

    `is_deferred_out` is off under PP, which once made it a usable stand-in,
    but it is also off on a P/D producer -- a rank that keeps its drafter
    loaded and still owes its DP peers the collectives `propose()` carries.
    """
    assert _processor_flags(_method("_dp_draft_lockstep_active")) == {
        "is_pipeline_parallel"
    }


def test_prefill_ready_events_are_recorded_after_model_submission():
    method = _method("forward")
    helper = _method("_record_kv_cache_ready")
    run_model = _attribute_calls(method, "run_model")
    ready_events = _attribute_calls(method, "_record_kv_cache_ready")
    helper_source = ast.unparse(helper)

    assert len(run_model) == 1
    assert len(ready_events) == 2
    assert all(run_model[0].lineno < event.lineno for event in ready_events)
    assert "batch.total_seqs_num_prefill <= 0" in helper_source
    assert "batch.is_final_chunk" in helper_source
    assert "if is_final" in helper_source
    assert "record_kv_cache_ready" in helper_source


def test_cudagraph_capture_runs_in_inference_mode():
    """Capture must match the inference mode used by warmup and serving.

    Some backends lazily allocate persistent output buffers during an earlier
    inference-mode warmup.  Capturing outside that mode makes a later in-place
    update of those inference tensors fail, for example in a padded MoE bucket.
    """
    method = _method("capture_cudagraph")

    assert "torch.inference_mode()" in {
        ast.unparse(decorator) for decorator in method.decorator_list
    }


def test_late_draft_uploads_are_staged_by_prepare_model():
    """Draft setup must not start a new pinned H2D after the staging event."""
    prepare_model = _method("prepare_model")
    propose = _method("propose_draft_token_ids")
    compute_draft_kv = _method(
        "compute_draft_kv",
        path=EAGLE_PROPOSER,
        class_name="EagleProposer",
    )

    assert len(_attribute_calls(prepare_model, "anchors_to_gpu")) == 1
    # Zero, not one: the per-request verify lengths used to be staged here into
    # their own pinned buffer, and now ride `cu_seqlens_q`, which
    # the attention builder's `prepare_query_metadata` stages once per step.
    #
    # This walks `prepare_model`'s own body, so it sees neither that upload nor
    # any other a callee makes -- it catches a copy written HERE, not a second
    # copy of the same buffer. That one is enforced by there being a single
    # publisher, not by this count.
    assert len(_attribute_calls(prepare_model, "copy_to_gpu")) == 0
    assert not _attribute_calls(propose, "anchors_to_gpu")
    assert not _attribute_calls(propose, "copy_to_gpu")
    assert not _attribute_calls(compute_draft_kv, "anchors_to_gpu")


def _model_call_lines(method: ast.FunctionDef, owner: str, attribute: str):
    """Line numbers of ``self.<owner>.<attribute>(...)`` calls."""
    return [
        call.lineno
        for call in _attribute_calls(method, attribute)
        if ast.unparse(call.func) == f"self.{owner}.{attribute}"
    ]


def test_the_model_startup_hook_runs_after_capture_with_the_first_decode_batch():
    """A step override prepares its launches once, after the captures and the cache
    reset, from the first decode capture's metadata and its token count."""
    method = _method("capture_cudagraph")
    (startup,) = _attribute_calls(method, "startup")  # the one call, on the model below
    assert ast.unparse(startup.func) == "self.model.startup"
    assert [ast.unparse(arg) for arg in startup.args] == [
        "input_ids[:startup_tokens]",
        "startup_md",
    ]
    (reset,) = _model_call_lines(
        method, "attn_metadata_builder", "reset_cache_after_capture"
    )
    assert reset < startup.lineno
    # what it allocates is not counted as the graphs' memory
    (measured,) = (
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_alloc_bytes"
    )
    assert measured.lineno < startup.lineno
    # guarded by an override being set and a decode batch having been captured
    guard = next(
        node
        for node in ast.walk(method)
        if isinstance(node, ast.If)
        and any(child is startup for child in ast.walk(node))
        and "_step_override" in ast.unparse(node.test)
    )
    assert "startup_batch is not None" in ast.unparse(guard.test)
    # the batch is remembered from the first capture's build, before any capture runs
    sources = ast.unparse(method)
    assert "startup_batch = (attn_metadata, running_tokens)" in sources
    assert sources.index("startup_batch = None") < sources.index(
        "startup_batch = (attn_metadata, running_tokens)"
    )


def test_a_served_steps_spec_counts_share_the_status_mirror():
    """The verdict's spec counts are a slice of the status the step wrote to host
    memory: the slice attaches the status mirror's first two rows, so its transfer
    skips the D2H copy."""
    method = _method("postprocess")
    (attach,) = (
        call
        for call in ast.walk(method)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "attach_host_mirror"
    )
    assert [ast.unparse(arg) for arg in attach.args] == [
        "spec_counts",
        "mirror[0][:2]",
        "mirror[1]",
    ]
