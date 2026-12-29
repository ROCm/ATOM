# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Source-level contracts for ModelRunner's staging-buffer lifetime.

Importing ModelRunner pulls in the GPU attention stack.  These tests inspect
the method AST instead so they remain part of the non-GPU pre-checkin suite.
"""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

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


def _function(name: str, **names):
    """The method as a function, `names` standing for the module's."""
    method = _method(name)
    method.decorator_list = []
    exec(compile(ast.Module([method], []), str(MODEL_RUNNER), "exec"), names)
    return names[name]


class _Events:
    """Events that note the forward they were recorded in, and what waits did."""

    def __init__(self):
        self.now = None
        self.log = []

    def __call__(self):
        event = SimpleNamespace(forward=None)

        def record():
            event.forward = self.now
            self.log.append((self.now, "record"))

        event.record = record
        event.synchronize = lambda: self.log.append((self.now, "wait", event.forward))
        return event

    def note(self, what):
        return lambda: self.log.append((self.now, what))


def _stage(events: _Events, lead: int, pp_size: int = 8) -> SimpleNamespace:
    runner = SimpleNamespace(
        config=SimpleNamespace(pipeline_parallel_size=pp_size),
        enforce_eager=True,
        forward_vars={},
        h2d_owner=SimpleNamespace(
            begin=events.note("begin"), finish=events.note("finish")
        ),
        _fv_begun=(),
    )
    _function(
        "_init_forward_vars_ring",
        CpuGpuBuffer=object,
        deque=deque,
        envs=SimpleNamespace(ATOM_PP_LAUNCH_LEAD=lead, ATOM_PP_PREFILL_GRAPHS=False),
        logger=SimpleNamespace(info=lambda *_: None),
        torch=SimpleNamespace(cuda=SimpleNamespace(Event=events)),
    )(runner)
    return runner


def _launch(runner: SimpleNamespace, events: _Events, forwards: int) -> None:
    gate = _function("_gate_staging_reuse")
    mark = _function("_mark_staging_h2d_enqueued")
    for events.now in range(forwards):
        gate(runner)
        mark(runner)


@pytest.mark.parametrize("lead", [1, 2, 8])
def test_launch_lead_bounds_every_forward_of_a_stage(lead):
    """Forward N waits until the GPU has begun forward N - lead.

    The wait in `DescriptorStaging` covers only forwards that copy a state.
    With few state images most do not, and a stage launched up to its ring.
    """
    events = _Events()
    _launch(_stage(events, lead), events, 20)
    waited = [entry[2] for entry in events.log if entry[1] == "wait"]
    assert waited == [None] * lead + list(range(20 - lead))


def test_launch_lead_waits_first_and_records_after_the_uploads():
    events = _Events()
    _launch(_stage(events, 1), events, 2)
    assert events.log == [
        (0, "wait", None),
        (0, "begin"),
        (0, "finish"),
        (0, "record"),
        (1, "wait", 0),
        (1, "begin"),
        (1, "finish"),
        (1, "record"),
    ]


@pytest.mark.parametrize(("lead", "pp_size"), [(0, 8), (1, 1)])
def test_no_launch_lead_without_the_switch_or_the_pipeline(lead, pp_size):
    """One stage has one slot, whose gate already admits one forward of lead."""
    events = _Events()
    _launch(_stage(events, lead, pp_size), events, 3)
    assert {entry[1] for entry in events.log} == {"begin", "finish"}


def test_a_replaying_pass_stages_into_the_graph_slot_the_rest_in_turn():
    """ATOM_PP_PREFILL_GRAPHS: a stage's prefill graphs read the forward_vars
    slot they were recorded on, the ring's last, so a pass that replays them
    stages there; every other pass takes the other slots in turn."""
    runner = SimpleNamespace(
        config=SimpleNamespace(pipeline_parallel_size=4),
        enforce_eager=True,
        forward_vars={},
        _fv_begun=(),
        _fv_turn=0,
    )
    _function(
        "_init_forward_vars_ring",
        CpuGpuBuffer=object,
        deque=deque,
        envs=SimpleNamespace(ATOM_PP_LAUNCH_LEAD=0, ATOM_PP_PREFILL_GRAPHS=True),
        logger=SimpleNamespace(info=lambda *_: None),
        torch=SimpleNamespace(cuda=SimpleNamespace(Event=object)),
    )(runner)
    assert (len(runner._fv_ring), runner._pp_graph_slot) == (4, 3)
    picked = []
    runner._select_forward_vars = lambda: picked.append(runner._fv_idx)
    steps = (False, True, True, False, False, True, False, False)
    advance = _function(
        "_advance_forward_vars",
        ScheduledBatch=object,
        replays_pp_prefill_graph=lambda runner, replays: replays,
    )
    assert [advance(runner, replays) for replays in steps] == list(steps)
    assert picked == [1, 3, 3, 2, 0, 3, 1, 2]


def test_forward_runs_a_step_as_the_slot_it_staged_in():
    """`forward` hands its batch to `_advance_forward_vars` and the answer,
    whether the step replays the prefill graphs, to `prepare_model`, which turns
    them on for that step alone."""
    forward = _method("forward")
    (advance,) = _attribute_calls(forward, "_advance_forward_vars")
    (prepare,) = _attribute_calls(forward, "prepare_model")
    (answer,) = [
        node.targets[0].id
        for node in ast.walk(forward)
        if isinstance(node, ast.Assign) and node.value is advance
    ]
    assert [ast.unparse(arg) for arg in advance.args] == ["batch"]
    assert [ast.unparse(arg) for arg in prepare.args] == ["batch", answer]


@pytest.mark.parametrize(
    "tokens, mixed, dummy",
    [
        (100, False, False),
        (512, False, False),
        (513, False, False),
        (100, True, False),
        (100, False, True),
        (0, False, False),
    ],
)
def test_a_stage_picks_the_graph_slot_on_the_steps_that_replay(tokens, mixed, dummy):
    """`replays_pp_prefill_graph` stages a forward in the graphs' slot exactly
    where `ForwardMode.decide`, given the graphs (`prepare_model` passes
    enforce_eager off then), replays a prefill bucket: a prefill-only pass that
    fits one. A mixed step or a dummy one stays in the eager slots."""
    from unittest import mock

    import numpy as np

    from atom.model_engine.pp_prefill_graphs import replays_pp_prefill_graph
    from atom.utils.forward_context import ForwardMode
    from atom.utils.region_graph import TokenGraph

    buckets = (128, 256, 512)
    batch = SimpleNamespace(
        total_seqs_num=1 + mixed,
        total_seqs_num_prefill=1 if tokens else 0,
        total_tokens_num=tokens + mixed,
        total_tokens_num_prefill=tokens,
        total_tokens_num_decode=int(mixed) if tokens else 1,
        num_scheduled_tokens=np.ones(1 + mixed, dtype=np.int32),
        has_prefill=bool(tokens),
        is_mixed=mixed,
        is_dummy_run=dummy,
        final_prefill_requests=lambda: 0,
    )
    with mock.patch.object(
        TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: buckets if phase == "prefill" else ()),
    ):
        replays = replays_pp_prefill_graph(SimpleNamespace(_pp_graph_slot=7), batch)
        mode = ForwardMode.decide(
            batch=batch,
            dp_size=1,
            dp_group=None,
            enforce_eager=not replays,
            step_needs_eager=False,
            capture_sizes=np.asarray([0], dtype=np.int32),
            is_block_drafter=False,
            tbo_on=False,
            local_tbo=(False, False, 0, 0),
            max_seqlen_q=1,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
        )
    assert replays == (tokens in (100, 512) and not mixed and not dummy)
    assert mode.prefill_token_graph == replays


def test_the_graph_slot_is_gated_on_its_uploads_alone():
    """The prefill graphs' slot records no end-of-forward event: its reuse waits
    for its staging H2D alone, as a one-slot ring does, so back-to-back replays
    launch ahead like eager forwards."""
    recorded = []
    events = [SimpleNamespace(record=lambda i=i: recorded.append(i)) for i in range(3)]
    record = _function("_record_forward_vars_event")
    for idx in (0, 2, 1, 2):
        record(
            SimpleNamespace(
                _fv_ring=[{}] * 3, _fv_slot_events=events, _pp_graph_slot=2, _fv_idx=idx
            )
        )
    assert recorded == [0, 1]


def _recording_stage(
    monkeypatch,
    sizes_here,
    sizes_everywhere,
    *,
    ipc=True,
    declared=(256,),
    weight_sync=False,
):
    """`record_pp_prefill_graphs` on a stage whose recording records nothing,
    the buckets ``sizes_here`` here and ``sizes_everywhere`` on the stages;
    AITER's parallel state stubbed (CI has no AITER)."""
    import contextlib
    import sys
    import types

    from atom.model_engine import pp_prefill_graphs

    log = []
    builder = SimpleNamespace(
        prefill_token_graph_sizes=declared,
        blank_cache_write_targets=lambda: log.append("blank"),
        reset_cache_after_capture=lambda: log.append("reset"),
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(weight_sync_runner=weight_sync),
        _pp_ipc=ipc,
        attn_metadata_builder=builder,
        _fv_idx=1,
        _pp_graph_slot=3,
        h2d_owner=SimpleNamespace(begin=lambda: None, finish=lambda: None),
        _record_prefill_graphs=lambda: log.append(("record", runner._fv_idx)),
    )
    runner._select_forward_vars = lambda: log.append(("slot", runner._fv_idx))

    def gather(out, sizes, group):
        out[:] = [sizes, *sizes_everywhere]

    parallel_state = types.ModuleType("aiter.dist.parallel_state")
    parallel_state.graph_capture = contextlib.nullcontext
    parallel_state.get_pp_group = lambda: SimpleNamespace(
        world_size=1 + len(sizes_everywhere), cpu_group=None
    )
    for name, module in (
        ("aiter", types.ModuleType("aiter")),
        ("aiter.dist", types.ModuleType("aiter.dist")),
        ("aiter.dist.parallel_state", parallel_state),
    ):
        module.__path__ = getattr(module, "__path__", [])
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        pp_prefill_graphs,
        "retain_eager_cache",
        lambda primed: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        pp_prefill_graphs,
        "TokenGraph",
        SimpleNamespace(captured_sizes=lambda phase: sizes_here),
    )
    monkeypatch.setattr(
        pp_prefill_graphs.torch.distributed, "all_gather_object", gather
    )
    return (
        runner,
        log,
        lambda: pp_prefill_graphs.record_pp_prefill_graphs(runner, True),
    )


def test_a_stage_records_on_the_graph_slot_and_returns_to_its_turn(monkeypatch):
    runner, log, record = _recording_stage(monkeypatch, (256, 512), [(256, 512)])
    record()
    assert log == [("slot", 3), "blank", ("record", 3), "reset", ("slot", 1)]
    assert runner._fv_idx == 1


def test_stages_that_recorded_other_buckets_stop_the_server(monkeypatch):
    """What one stage sends padded to a bucket the next must replay too."""
    _, _, record = _recording_stage(monkeypatch, (256, 512), [(256,)])
    with pytest.raises(RuntimeError, match="unequal prefill buckets"):
        record()


@pytest.mark.parametrize("ipc, declared", [(False, (256,)), (True, None)])
def test_the_switch_refuses_a_setup_it_was_not_measured_on(monkeypatch, ipc, declared):
    """Not over the IPC boundary, or a builder that declares no buckets (whose
    graphs the KV budget leaves out): the server does not start."""
    _, log, record = _recording_stage(
        monkeypatch, (256,), [(256,)], ipc=ipc, declared=declared
    )
    with pytest.raises(RuntimeError, match="serves Kimi-K3.1"):
        record()
    assert not log


def test_the_switch_refuses_a_weight_sync_runner(monkeypatch):
    """Rollout sleep frees the weights and the KV pool the graphs read, and its
    release and recapture skip an --enforce-eager runner."""
    _, log, record = _recording_stage(monkeypatch, (256,), [(256,)], weight_sync=True)
    with pytest.raises(RuntimeError, match="weight-sync"):
        record()
    assert not log


@pytest.mark.parametrize("slot", [None, 3])
def test_warmup_records_the_prefill_graphs_on_a_stage_with_their_slot(slot):
    """`warmup_kv_cache` hands its priming answer to the recording, on a stage
    the ring kept a graph slot for (ATOM_PP_PREFILL_GRAPHS) alone."""
    recorded = []
    warmup = _function(
        "warmup_kv_cache",
        warmup_mixed_cache=lambda runner: "primed",
        record_pp_prefill_graphs=lambda runner, primed: recorded.append(primed),
    )
    assert warmup(SimpleNamespace(_pp_graph_slot=slot)) == "primed"
    assert recorded == ([] if slot is None else ["primed"])


def test_a_later_stage_records_on_the_bank_it_will_receive():
    """A later stage over the IPC boundary receives a full block-major bank
    (`PPIpcReceiver._bank`); its recording reads one laid out the same."""
    import torch

    from atom.models.utils import IntermediateTensors

    got = {}

    class Model:
        def __call__(self, ids, positions, **kw):
            got.update(kw)

        @staticmethod
        def make_empty_intermediate_tensors(rows, dtype, device):
            return IntermediateTensors(
                {
                    "hidden_states": torch.zeros(rows, 8),
                    "block_residual": torch.zeros(rows, 1, 8),
                }
            )

        @staticmethod
        def pp_ipc_bank_blocks():
            return 3

    runner = SimpleNamespace(
        running_tokens_per_dp_rank=None,
        config=SimpleNamespace(torch_dtype=torch.float32),
        device="cpu",
        h2d_owner=SimpleNamespace(check_sealed=lambda: None),
        forward_vars={
            "input_ids": SimpleNamespace(gpu=torch.zeros(16, dtype=torch.long))
        },
        model=Model(),
        pp_aux_relay=SimpleNamespace(
            recorded_forward=lambda rows, recording: told.append((rows, recording))
        ),
    )
    told = []
    forward = SimpleNamespace(tr_graph=None)
    fn = _function(
        "_run_capture_prefill",
        set_forward_context=lambda **kw: None,
        get_forward_context=lambda: forward,
        get_pp_group=lambda: SimpleNamespace(is_first_rank=False),
    )
    context = SimpleNamespace(scheduled_tokens=4, positions=torch.zeros(4))
    fn(runner, None, context, "record")
    bank = got["intermediate_tensors"]["block_residual"]
    assert bank.shape == (4, 3, 8)
    assert bank.stride() == torch.zeros(3, 4, 8).transpose(0, 1).stride()
    # The aux relay learns each pass's rows, and which one records
    # (`PPAuxRelay.recorded_forward`), so a replay can pack its payload.
    fn(runner, None, context, None)
    assert told == [(4, True), (4, False)]


@pytest.mark.parametrize("first, blocks", [(True, 3), (False, 0)])
def test_a_capture_pass_without_a_bank_or_a_relay(first, blocks):
    """The first stage records on nothing received; a later one with a
    token-major bank (no `pp_ipc_bank_blocks`) on the tensors as made; and a
    server without an aux relay tells none."""
    import torch

    from atom.models.utils import IntermediateTensors

    got = {}
    made = IntermediateTensors(
        {"hidden_states": torch.zeros(4, 8), "residual": torch.zeros(4, 8)}
    )

    class Model:
        def __call__(self, ids, positions, **kw):
            got.update(kw)

        @staticmethod
        def make_empty_intermediate_tensors(rows, dtype, device):
            return made

    if blocks:
        Model.pp_ipc_bank_blocks = staticmethod(lambda: blocks)
    runner = SimpleNamespace(
        running_tokens_per_dp_rank=None,
        config=SimpleNamespace(torch_dtype=torch.float32),
        device="cpu",
        h2d_owner=SimpleNamespace(check_sealed=lambda: None),
        forward_vars={
            "input_ids": SimpleNamespace(gpu=torch.zeros(16, dtype=torch.long))
        },
        model=Model(),
        pp_aux_relay=None,
    )
    fn = _function(
        "_run_capture_prefill",
        set_forward_context=lambda **kw: None,
        get_forward_context=lambda: SimpleNamespace(tr_graph=None),
        get_pp_group=lambda: SimpleNamespace(is_first_rank=first),
    )
    fn(runner, None, SimpleNamespace(scheduled_tokens=4, positions=None), "record")
    assert got == ({} if first else {"intermediate_tensors": made})
    assert list(made.tensors) == ["hidden_states", "residual"]


def test_the_prefill_graphs_switch_refuses_a_server_without_pipeline_stages():
    """Its K3.1 break and its reserve were measured on pipeline stages."""
    runner = SimpleNamespace(
        config=SimpleNamespace(pipeline_parallel_size=1), forward_vars={}
    )
    with pytest.raises(RuntimeError, match="pipeline-parallel server alone"):
        _function(
            "_init_forward_vars_ring",
            envs=SimpleNamespace(ATOM_PP_LAUNCH_LEAD=0, ATOM_PP_PREFILL_GRAPHS=True),
            torch=SimpleNamespace(cuda=SimpleNamespace(Event=object)),
            logger=SimpleNamespace(info=lambda *_: None),
        )(runner)
