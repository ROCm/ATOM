# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prefill token graphs under PP with enforce_eager (`ATOM_PP_PREFILL_TOKEN_GRAPH`):
`ForwardMode.decide` pads a prefill to a recorded bucket while request and
decode graphs stay off; a PP stage's `IntermediateTensors` are bucketed and
copied in like any tensor argument; a recording per ring slot is a bucket of
its own, never a size of its own. No device needed."""

import types
from unittest import mock

import numpy as np
import torch

from atom.models.utils import IntermediateTensors
from atom.utils import forward_context as fc
from atom.utils import region_graph
from atom.utils.forward_context import ForwardMode
from atom.utils.region_graph import TokenGraph

LADDER = np.asarray([1, 2, 4, 8], dtype=np.int32)
BUCKETS = (256, 512, 1024)


def _prefill(tokens):
    return types.SimpleNamespace(
        total_seqs_num=1,
        total_seqs_num_prefill=1,
        total_tokens_num=tokens,
        total_tokens_num_prefill=tokens,
        total_tokens_num_decode=0,
        num_scheduled_tokens=np.full(1, tokens, dtype=np.int32),
        has_prefill=True,
        is_dummy_run=False,
        final_prefill_requests=lambda: 1,
    )


def _decide(tokens, **kw):
    args = {
        "batch": _prefill(tokens),
        "dp_size": 1,
        "dp_group": None,
        "enforce_eager": True,
        "step_needs_eager": False,
        "capture_sizes": LADDER,
        "is_block_drafter": False,
        "tbo_on": False,
        "local_tbo": (False, False, 0, 0),
        "max_seqlen_q": 1,
        "running_tokens_per_dp_rank": np.zeros(1, dtype=np.int32),
        **kw,
    }
    with mock.patch.object(
        TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: BUCKETS if phase == "prefill" else ()),
    ):
        return ForwardMode.decide(**args)


def test_eager_pp_pads_a_prefill_to_its_bucket_and_replays_nothing_else():
    mode = _decide(300, eager_prefill_token_graphs=True)
    assert mode.token_graph and mode.prefill_token_graph
    assert mode.running_tokens == 512 and mode.scheduled_tokens == 300
    assert not mode.req_graphs and not mode.use_cudagraph


def test_eager_without_the_switch_stays_eager():
    mode = _decide(300)
    assert not mode.token_graph and mode.running_tokens == 300


def test_a_prefill_past_the_largest_bucket_or_needing_eager_stays_eager():
    assert not _decide(2000, eager_prefill_token_graphs=True).token_graph
    mode = _decide(300, eager_prefill_token_graphs=True, step_needs_eager=True)
    assert not mode.token_graph and mode.running_tokens == 300


class _Stage:
    """A PP stage's forward: hidden states and residual in, both out."""

    def __init__(self):
        self.calls = []

    def __call__(self, ids, positions, intermediate_tensors=None, scale=1.0):
        self.calls.append(intermediate_tensors)
        h = intermediate_tensors["hidden_states"] * scale + ids.unsqueeze(1)
        return IntermediateTensors(
            {"hidden_states": h, "residual": intermediate_tensors["residual"]}
        )


def _it(n, value=1.0):
    return IntermediateTensors(
        {
            "hidden_states": torch.full((n, 4), value),
            "residual": torch.full((n, 4), -value),
        }
    )


def test_a_container_is_spread_into_tensors_and_put_back_for_the_forward():
    stage = _Stage()
    ids = torch.arange(3.0)
    for args, kwargs in (
        ((ids, ids, _it(3)), {"scale": 2.0}),
        ((ids, ids), {"intermediate_tensors": _it(3), "scale": 2.0}),
    ):
        flat_args, flat_kwargs, forward = region_graph._flatten_named_tensors(
            args, kwargs, stage
        )
        # Every tensor the recording buckets and copies in, the container's too.
        tensors = region_graph._tensors(flat_args, flat_kwargs)
        assert len(tensors) == 4
        assert TokenGraph.key(flat_args, flat_kwargs) == ((3,), (3,), (3, 4), (3, 4))
        out = forward(*flat_args, **flat_kwargs)
        assert isinstance(stage.calls[-1], IntermediateTensors)
        assert torch.equal(out["hidden_states"], 2.0 + ids.unsqueeze(1).expand(3, 4))
        assert torch.equal(out["residual"], torch.full((3, 4), -1.0))


def test_arguments_without_a_container_pass_through():
    args, kwargs = (torch.ones(2),), {"x": None}
    stage = object()
    assert region_graph._flatten_named_tensors(args, kwargs, stage) == (
        args,
        kwargs,
        stage,
    )


def test_a_recorded_container_output_comes_back_as_its_own_type(monkeypatch):
    monkeypatch.setattr(region_graph, "weak_ref_tensors", lambda t: ("weak", t))
    weak = region_graph._weak_output(_it(2))
    assert isinstance(weak, IntermediateTensors)
    assert weak["hidden_states"][0] == "weak"


def test_any_other_recorded_output_is_weakened_as_before(monkeypatch):
    """Every output but a named-tensor container goes through
    `weak_ref_tensors` unchanged, as on main: a tensor, a tuple or list, and
    whatever they hold (a nested list, a non-tensor) as that function treats
    it."""
    seen = []
    monkeypatch.setattr(
        region_graph, "weak_ref_tensors", lambda t: seen.append(t) or ("weak", t)
    )
    for output in (torch.ones(1), (torch.ones(1), [torch.ones(1)], 3), [None]):
        assert region_graph._weak_output(output) == ("weak", output)
        assert seen.pop() is output
    assert region_graph._weak_output(None) is None and not seen


def test_each_ring_slot_records_and_replays_its_own_bucket(monkeypatch):
    """A recording per slot under one bucket size: the step's slot picks it,
    and `captured_sizes` still counts the size once."""
    recorded = []

    def fake_record(self, forward, args=(), kwargs=None, key=None, phase=None):
        recorded.append(key)
        self._buckets[(phase, key)] = None
        self._captured[(phase, key)] = {"prefill"}
        TokenGraph._sizes.clear()
        return "recorded"

    def fake_replay(self, args=(), kwargs=None, key=None, phase=None):
        return ("replayed", key[-1])

    monkeypatch.setattr(TokenGraph, "record", fake_record)
    monkeypatch.setattr(TokenGraph, "replay", fake_replay)
    context = types.SimpleNamespace(is_prefill=True, forward_mode=None, step_rows=0)
    forward_ctx = types.SimpleNamespace(
        tr_graph="record", token_graph_variant=None, context=context
    )
    monkeypatch.setattr(fc, "get_forward_context", lambda: forward_ctx)
    owner = types.SimpleNamespace()
    ids = torch.zeros(256)
    for slot in range(3):
        forward_ctx.token_graph_variant = slot
        region_graph._run_token_graph(owner, lambda *a: None, (ids, ids), {}, True)
    assert [k[-1] for k in recorded] == [("variant", s) for s in range(3)]
    assert TokenGraph.captured_sizes("prefill") == (256,)
    forward_ctx.tr_graph = "replay"
    forward_ctx.token_graph_variant = 1
    got = region_graph._run_token_graph(owner, lambda *a: None, (ids, ids), {}, True)
    assert got == ("replayed", ("variant", 1))
    TokenGraph._live.discard(owner.__dict__["_token_graph"])
    TokenGraph._sizes.clear()


def test_only_eager_pp_with_the_flag_records(monkeypatch):
    """The one predicate (`config.pp_prefill_token_graphs_on`) the engine
    core, the runner, the rollout refusal and the compile-cache key ask."""
    from atom.config import pp_prefill_token_graphs_on as on

    def cfg(eager=True, pp=2):
        return types.SimpleNamespace(enforce_eager=eager, pipeline_parallel_size=pp)

    monkeypatch.delenv("ATOM_PP_PREFILL_TOKEN_GRAPH", raising=False)
    assert not on(cfg())
    monkeypatch.setenv("ATOM_PP_PREFILL_TOKEN_GRAPH", "1")
    assert on(cfg())
    assert not on(cfg(eager=False))
    assert not on(cfg(pp=1))


def test_a_rollout_runner_refuses_the_flag_before_it_builds():
    """Sleep / wake recapture skips enforce_eager runners, so their token
    graphs would replay freed weights: the RLHF runner refuses the flag before
    `ModelRunner.__init__` allocates anything (its module needs the real AITER,
    so this reads its source)."""
    import ast
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "atom"
        / "rollout"
        / "model_runner_ext.py"
    ).read_text()
    cls = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "RLHFModelRunner"
    )
    init = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    order = [ast.unparse(stmt) for stmt in init.body]
    refusal = next(
        i for i, text in enumerate(order) if "pp_prefill_token_graphs_on(" in text
    )
    build = next(i for i, text in enumerate(order) if "super().__init__" in text)
    assert refusal < build and "raise ValueError" in order[refusal]


class _Decided(Exception):
    """Stops `prepare_model` right after the step's shape is settled."""


def test_the_runner_pads_an_eager_pp_prefill_to_its_recorded_bucket(monkeypatch):
    """Through the real `ModelRunner.prepare_model`: a runner holding PP
    prefill token graphs (`pp_token_graphs`) hands that to `ForwardMode`, and
    the step is padded to the recorded bucket; without them it stays at its
    own size."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")

    def runner(graphs):
        decided = []

        def cut(mode, batch):
            decided.append(mode)
            raise _Decided

        r = types.SimpleNamespace(
            config=types.SimpleNamespace(
                enable_dwdp=True, enable_tbo=False, enable_tbo_decode=False
            ),
            enforce_eager=True,
            graphs_off=True,
            pp_token_graphs=graphs,
            attn_metadata_builder=types.SimpleNamespace(
                step_needs_eager=lambda batch: False
            ),
            capture_sizes_np=LADDER,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
            tbo_decode_graphs=None,
            _dspark_apply_q_bucket=lambda batch: None,
            _local_tbo_eligibility=lambda batch: (False, False, 0, 0),
            _producer_graph_shapes=lambda: None,
            _cut_ubatches=cut,
        )
        return r, decided

    batch = _prefill(300)
    batch.num_spec_step = 0
    modes = {}
    with mock.patch.object(
        TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: BUCKETS if phase == "prefill" else ()),
    ):
        for graphs in (object(), None):
            r, decided = runner(graphs)
            try:
                runner_module.ModelRunner.prepare_model(r, batch)
            except _Decided:
                pass
            (modes[graphs is not None],) = decided
    assert modes[True].prefill_token_graph and modes[True].running_tokens == 512
    assert not modes[False].token_graph and modes[False].running_tokens == 300
