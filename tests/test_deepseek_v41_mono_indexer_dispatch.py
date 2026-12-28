# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native hook activation, layer ownership and prefill/width fallback."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from atom.models.deepseek_v41.mono import decode_step
from atom.models.deepseek_v41.mono import indexer_dispatch as module
from atom.models.deepseek_v41.mono.config import indexer_enabled
from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.mono.dsa_indexer.build import DP_MAX_ROWS, MAX_ROWS


def key_plan(dpa=False, world=4):
    """A deployment's indexer plan (``indexer_plan.key_plan``'s fields)."""
    return KeyPlan(
        rows=DP_MAX_ROWS if dpa else MAX_ROWS,
        world=1 if dpa else world,
        dpa=dpa,
        bound_max=8192,
        full_ratio=None,
        local=False,
        bucketed=True,
        hidden=5120,
        query_rank=1280,
    )


def config(dp=False, layout="mfma"):
    return SimpleNamespace(
        max_model_len=8192,
        index_cache_dtype="fp4",
        index_cache_layout=layout,
        enable_dp_attention=dp,
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]),
        speculative_config=None,
    )


class Model(nn.Module):
    def __init__(self, md=None):
        super().__init__()
        self.layers = [SimpleNamespace(attn=SimpleNamespace(indexer=SimpleNamespace()))]
        self.md = md
        self.calls = []
        self.layer = False
        self.fail = False

    def uses_layer_mono(self, *args):
        return self.layer

    def layer_width(self, rows):
        return False

    def forward(self, ids, positions, **kwargs):
        # the indexer this forward's selecting layers read (``BatchStep.indexer``)
        self.calls.append(self.md.step.indexer)
        if self.fail:
            raise RuntimeError("forward failed")
        return ids + 1


def setup(monkeypatch):
    md = SimpleNamespace(
        cache=object(), step=SimpleNamespace(indexer=None), engram_embeddings="rows"
    )
    model = Model(md)
    runner = SimpleNamespace(begin_step=Mock())
    lazy = SimpleNamespace(runner=runner, ready=Mock(return_value=True))
    monkeypatch.setattr(module, "LazyRunner", lambda *args: lazy)
    monkeypatch.setattr(
        module, "get_forward_context", lambda: SimpleNamespace(attn_metadata=md)
    )
    monkeypatch.setattr(module, "step_supported", lambda *args, **kwargs: True)
    wrapped = module.MonoIndexerModel(model, model, config(), key_plan(), object())
    return model, wrapped, lazy, md


def test_hook_is_active_only_for_the_supported_forward(monkeypatch):
    raw, wrapped, lazy, md = setup(monkeypatch)
    ids = torch.arange(8)
    assert torch.equal(wrapped(ids, ids), ids + 1)
    assert raw.calls == [lazy.runner]
    lazy.runner.begin_step.assert_called_once_with(8, md.cache, md.step, "rows")
    assert md.step.indexer is None
    raw.fail = True
    with pytest.raises(RuntimeError, match="forward failed"):
        wrapped(ids, ids)
    assert md.step.indexer is None


def test_unsupported_step_runs_the_native_indexer(monkeypatch):
    raw, wrapped, lazy, _ = setup(monkeypatch)
    lazy.ready.return_value = False
    ids = torch.arange(8)
    assert torch.equal(wrapped(ids, ids), ids + 1)
    assert raw.calls == [None]
    lazy.runner.begin_step.assert_not_called()


@pytest.mark.parametrize(
    "requests,max_q,standalone",
    [
        # 288 one-row requests: 288 walk pieces, past BLOCKS tasks
        (288, 1, False),
        # 48 six-row requests: one piece each
        (48, 6, True),
        # 18 sixteen-row requests: two pieces each
        (18, 16, True),
        # no request count or row count: not known to fit
        (0, 6, False),
        (48, 0, False),
    ],
)
def test_wide_step_takes_the_standalone_indexer_only_where_its_pieces_fit(
    monkeypatch, requests, max_q, standalone
):
    # A step of BLOCKS rows or more (``pieces_fit``): each FULL walk piece (a
    # request's rows, WALK_ROWS a piece) needs a task of its own.
    raw, wrapped, lazy, md = setup(monkeypatch)
    md.step.max_q_len = max_q
    forward = SimpleNamespace(
        context=SimpleNamespace(running_bs=requests), attn_metadata=md
    )
    monkeypatch.setattr(module, "get_forward_context", lambda: forward)
    ids = torch.arange(288)
    assert torch.equal(wrapped(ids, ids), ids + 1)
    assert raw.calls == [lazy.runner if standalone else None]
    assert lazy.runner.begin_step.called is standalone
    assert md.step.indexer is None


def test_dp_attention_keeps_rank_local_indexer_work(monkeypatch, indexer_module):
    # Attention DP ranks carry different requests and caches, so they cannot
    # exchange selections even if a TP process group exists for the FFN.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    monkeypatch.setattr(indexer_module, "bind_agreed", lambda bind, group: None)
    monkeypatch.setattr(indexer_module, "StepKernels", lambda *args: object())
    peers = Mock()
    monkeypatch.setattr(indexer_module, "owned_peer_buffer", peers)
    r = indexer_module.MonoIndexer(
        None, key_plan(dpa=True), object(), workspace=object()
    )
    assert r.world == 1 and r.rank == 0 and r._key(8).world == 1
    assert r.max_rows == DP_MAX_ROWS
    peers.assert_not_called()


def test_dp_attention_creates_the_indexer_without_a_collective(monkeypatch):
    # Under DP attention the ranks reach the indexer's first step apart (a
    # peer may sit in the MoE's EP collectives): its creation joins no group.
    made = {}

    class Indexer:
        def __init__(self, raw, plan, group, **kwargs):
            made.update(group=group, dpa=plan.dpa)

    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        types.SimpleNamespace(get_tp_group=lambda: SimpleNamespace(cpu_group="tp")),
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.models.deepseek_v41.mono.indexer",
        types.SimpleNamespace(MonoIndexer=Indexer),
    )
    created = []
    monkeypatch.setattr(
        module, "LazyRunner", lambda create, what: created.append(create) or Mock()
    )
    for dp, group in ((True, None), (False, "tp")):
        created.clear()
        module.MonoIndexerModel(Model(), Model(), config(dp), key_plan(dp), object())
        created[0]()
        assert made == {"group": group, "dpa": dp}


@pytest.mark.parametrize("tp,rows", [(2, 40), (2, 48)])
def test_tp2_large_batch_keeps_native_layers_and_mono_indexer(
    monkeypatch, tp, rows, dispatch_module
):
    dispatch = dispatch_module

    raw, _, lazy, md = setup(monkeypatch)
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "1")
    monkeypatch.setattr(dispatch, "step_supported", lambda *args, **kwargs: True)
    plan = SimpleNamespace(tp=tp, dp=1, max_rows=48)
    layer = dispatch.MonoDecodeModel(
        raw, None, plan, None, None, index_workspace=object()
    )
    layer._mono = SimpleNamespace(ready=Mock(), runner=SimpleNamespace(forward=Mock()))
    wrapped = module.MonoIndexerModel(
        layer, raw, config(), key_plan(world=tp), object()
    )
    ids = torch.arange(rows)
    assert torch.equal(wrapped(ids, ids), ids + 1)
    assert raw.calls == [lazy.runner]

    layer._mono.ready.assert_not_called()
    layer._mono.runner.forward.assert_not_called()
    lazy.runner.begin_step.assert_called_once_with(rows, md.cache, md.step, "rows")
    assert md.step.indexer is None


@pytest.mark.parametrize(
    "tp,rows,fp4,enabled",
    [
        (2, 8, True, "1"),
        (4, 40, True, "1"),
        (8, 40, True, "1"),
        (2, 40, False, "1"),
        (2, 40, True, "0"),
    ],
)
def test_other_layer_routes_do_not_prepare_native_indexer(
    monkeypatch, tp, rows, fp4, enabled, dispatch_module
):
    dispatch = dispatch_module

    raw, _, lazy, _ = setup(monkeypatch)
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", enabled)
    monkeypatch.setattr(dispatch, "step_supported", lambda *args, **kwargs: True)
    plan = SimpleNamespace(tp=tp, dp=1, max_rows=48)
    layer = dispatch.MonoDecodeModel(
        raw,
        None,
        plan,
        None,
        None,
        index_workspace=object() if indexer_enabled(fp4) else None,
    )
    layer_run = Mock(side_effect=lambda ids, positions: ids + 2)
    layer._mono = SimpleNamespace(
        ready=Mock(return_value=True), runner=SimpleNamespace(forward=layer_run)
    )
    wrapped = module.MonoIndexerModel(
        layer, raw, config(), key_plan(world=tp), object()
    )
    ids = torch.arange(rows)
    assert torch.equal(wrapped(ids, ids), ids + 2)
    assert raw.calls == []
    layer_run.assert_called_once()
    lazy.ready.assert_not_called()
    lazy.runner.begin_step.assert_not_called()


@pytest.fixture
def indexer_module(monkeypatch):
    """``mono.indexer`` against the kernel stand-ins: its host side (the
    plan, the widths it takes) runs on the CPU, no AITER or FlyDSL. Its kernel
    module registers its build key's builder at import
    (``runtime.kernels.builds``, once a key type), so each load registers into
    a copy of the registry."""
    from aiter_stub import atom_under_stubs

    from atom.mono.runtime import kernels

    monkeypatch.setattr(kernels, "_BINDINGS", dict(kernels._BINDINGS))
    with atom_under_stubs() as load:
        yield load("atom.models.deepseek_v41.mono.indexer")


def test_draft_runner_takes_no_index_workspace(monkeypatch):
    """The draft's runner (its own ``__init__``, not the target's) allocates
    its buffers through the target runner's code, which reads
    ``index_workspace``: the draft has no indexer, so it is None, and the draft
    stays on the mono path (an AttributeError there turned it off)."""
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        draft_runner = load("atom.models.deepseek_v41.mono.draft_runner")
        monkeypatch.setattr(
            draft_runner.DraftMonoRunner, "_bind_agreed", lambda self, bind: None
        )
        plan = SimpleNamespace(block_rows=6)
        runner = draft_runner.DraftMonoRunner(object(), plan)
    assert runner.index_workspace is None


@pytest.fixture
def dispatch_module(monkeypatch):
    from aiter_stub import atom_under_stubs

    def plan(*args):
        return SimpleNamespace(tp=4, dp=1, max_rows=48)

    def peer_embedding_fits(model, tp, dp):
        return False

    runners = (
        ("runner", "V41MonoDecodeRunner", "target_plan"),
        ("draft_runner", "DraftMonoRunner", "draft_plan"),
    )
    with atom_under_stubs() as load:
        for mod, cls, plan_name in runners:
            stub = types.ModuleType(f"atom.models.deepseek_v41.mono.{mod}")
            setattr(stub, cls, object)
            setattr(stub, plan_name, plan)
            if mod == "runner":
                stub.peer_embedding_fits = peer_embedding_fits
            monkeypatch.setitem(sys.modules, stub.__name__, stub)
        dispatch = load("atom.models.deepseek_v41.mono.dispatch")
        # the names dispatch bound at import, whichever runner modules a
        # test run imported before it
        for _, cls, plan_name in runners:
            monkeypatch.setattr(dispatch, cls, object)
            monkeypatch.setattr(dispatch, plan_name, plan)
        monkeypatch.setattr(dispatch, "peer_embedding_fits", peer_embedding_fits)
        yield dispatch


@pytest.mark.parametrize(
    "tp,dp,default_on,eligible",
    [
        (2, 0, True, True),
        (4, 0, True, True),
        (8, 0, True, True),
        (1, 2, True, True),
        (1, 4, True, True),
        (1, 8, True, True),
    ],
)
def test_indexer_default_and_explicit_override(
    monkeypatch, tp, dp, default_on, eligible
):
    monkeypatch.delenv("ATOM_DSV41_MONO_INDEXER", raising=False)
    assert indexer_enabled(True, dp_ranks=dp) == default_on
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "1")
    assert indexer_enabled(True, dp_ranks=dp) == eligible
    assert not indexer_enabled(False, dp_ranks=dp)
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "0")
    assert not indexer_enabled(True, dp_ranks=dp)


@pytest.mark.parametrize("rows,accepted", [(64, True), (65, False)])
def test_decode_row_limit(monkeypatch, rows, accepted):
    context = SimpleNamespace(is_prefill=False, running_tokens_are_unified=True)
    step = SimpleNamespace(decode=True, running_tokens=rows)
    forward = SimpleNamespace(
        context=context, ubatch_slices=None, attn_metadata=SimpleNamespace(step=step)
    )
    monkeypatch.setattr(decode_step, "get_forward_context", lambda: forward)
    assert decode_step.step_supported(rows, 64) is accepted


def _stub_index_deployment(monkeypatch):
    """``indexer_plan.key_plan`` and ``IndexerWorkspace`` as mocks: (plan,
    workspace, key_plan mock, workspace mock)."""
    plan, workspace = object(), object()
    plans = Mock(return_value=plan)
    create = Mock(return_value=workspace)
    for name, attr, value in (
        ("indexer_plan", "key_plan", plans),
        ("indexer_workspace", "IndexerWorkspace", create),
    ):
        stub = types.ModuleType(f"atom.models.deepseek_v41.mono.{name}")
        setattr(stub, attr, value)
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return plan, workspace, plans, create


@pytest.mark.parametrize("tp,dp", [(4, 0), (1, 2)])
def test_workspace_is_shared_at_install_before_any_decode(
    monkeypatch, dispatch_module, tp, dp
):
    dispatch = dispatch_module
    raw = Model()
    plan, workspace, plans, create = _stub_index_deployment(monkeypatch)
    layer = Mock(return_value=SimpleNamespace(uses_layer_mono=Mock()))
    hook = Mock()
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "1")
    monkeypatch.setattr(dispatch, "config_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "atom_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "dp_attention_ranks", lambda cfg: dp)
    monkeypatch.setattr(dispatch.hi_gate, "decide", lambda *args, **kwargs: False)
    monkeypatch.setattr(dispatch, "MonoDecodeModel", layer)
    monkeypatch.setattr(module, "MonoIndexerModel", hook)
    # atom_under_stubs imports a fresh copy, so patch that copy too.
    import atom.models.deepseek_v41.mono.indexer_dispatch as fresh

    monkeypatch.setattr(fresh, "MonoIndexerModel", hook)
    # the runners' preloader (``runner_aot``, imported at install): one,
    # handed to the layers. The stand-in from sys.modules: the package's
    # attribute, where an earlier import set it, dropped
    preloader = object()
    runner_aot = types.ModuleType("atom.models.deepseek_v41.mono.runner_aot")
    runner_aot.start = Mock(return_value=preloader)
    monkeypatch.setitem(sys.modules, runner_aot.__name__, runner_aot)
    monkeypatch.delattr(
        sys.modules["atom.models.deepseek_v41.mono"], "runner_aot", raising=False
    )
    cfg = SimpleNamespace(
        max_model_len=163840,
        index_cache_dtype="fp4",
        index_cache_layout="mfma",
        tensor_parallel_size=tp,
        enable_dp_attention=bool(dp),
    )
    builder = SimpleNamespace(
        model_runner=SimpleNamespace(
            forward_vars={
                "outputs": None,
                "temperatures": SimpleNamespace(gpu=None),
                "top_ps": SimpleNamespace(gpu=None),
                "input_ids": SimpleNamespace(gpu=None),
            }
        )
    )
    dispatch.install_mono_decode(raw, cfg, None, metadata_builder=builder)
    # one plan, decided at install, and its workspace, which the layers share
    plans.assert_called_once_with(raw, 163840, tp, dp)
    create.assert_called_once_with(raw, plan)
    assert layer.call_args.kwargs["index_workspace"] is workspace
    assert hook.call_args.args[1:] == (raw, cfg, plan, workspace)
    runner_aot.start.assert_called_once()
    assert runner_aot.start.call_args.args[0] is cfg
    assert layer.call_args.kwargs["preloader"] is preloader


def test_preshuffle_index_cache_installs_no_indexer(monkeypatch, dispatch_module):
    # The FP4 score walk reads the MFMA layout only: a preshuffle index cache
    # keeps the native indexer (no plan, no workspace).
    dispatch = dispatch_module
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "1")
    cfg = SimpleNamespace(index_cache_dtype="fp4", index_cache_layout="preshuffle")
    assert not dispatch._standalone_indexer(cfg, 0)
    cfg.index_cache_layout = "mfma"
    assert dispatch._standalone_indexer(cfg, 0)


@pytest.mark.parametrize(
    "flag,dp,refusal,hi,installed",
    [
        ("1", 4, None, "0", True),
        (None, 4, None, "0", True),
        ("0", 4, None, "0", False),
        ("1", 4, "unsupported geometry", "0", False),
        ("1", 4, None, "1", False),
        ("1", 8, None, "0", True),
    ],
)
def test_dp_native_install_is_local_and_default_on(
    monkeypatch, dispatch_module, flag, dp, refusal, hi, installed
):
    import atom.models.deepseek_v41.mono.indexer_dispatch as fresh

    dispatch = dispatch_module
    raw = Model()
    plan, workspace, plans, create = _stub_index_deployment(monkeypatch)
    hook = Mock(return_value="local indexer")
    monkeypatch.setattr(fresh, "MonoIndexerModel", hook)
    monkeypatch.setattr(dispatch, "dp_attention_ranks", lambda cfg: dp)
    monkeypatch.setattr(dispatch.hi_gate, "mode", lambda: hi)
    monkeypatch.setattr(
        dispatch,
        "config_refusal",
        lambda cfg, supported_dpa=(2,): refusal if dp in supported_dpa else "DP ranks",
    )
    if flag is None:
        monkeypatch.delenv("ATOM_DSV41_MONO_INDEXER", raising=False)
    else:
        monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", flag)
    cfg = SimpleNamespace(
        max_model_len=163840,
        index_cache_dtype="fp4",
        index_cache_layout="mfma",
        tensor_parallel_size=1,
        enable_dp_attention=True,
    )
    if not installed and hi == "1":
        # the hi path forced and the layers refused: an error, not a fallback
        with pytest.raises(RuntimeError, match="DP ranks"):
            dispatch.install_mono_decode(raw, cfg, None, metadata_builder=None)
        hook.assert_not_called()
        return
    got = dispatch.install_mono_decode(raw, cfg, None, metadata_builder=None)
    if installed:
        assert got == "local indexer"
        plans.assert_called_once_with(raw, 163840, 1, dp)
        create.assert_called_once_with(raw, plan)
        wrapped, actual_model, actual_config, actual_plan, ws = hook.call_args.args
        assert isinstance(wrapped, fresh.NativeDecodeModel)
        assert actual_model is raw and actual_config is cfg
        assert actual_plan is plan and ws is workspace
        assert not wrapped.uses_layer_mono(None, None)
    else:
        # the layers' own refusal: the native model, no indexer
        assert got is raw
        create.assert_not_called()
        hook.assert_not_called()


def test_rank_local_indexer_serves_up_to_dp_max_rows(indexer_module):
    # DP attention: a rank's standalone indexer takes steps up to DP_MAX_ROWS
    # rows (their coarse width held); wider ones run the native indexer.
    build = indexer_module.build
    r = object.__new__(indexer_module.MonoIndexer)
    r.plan = key_plan(dpa=True)
    r.max_rows, r._frozen = r.plan.rows, True
    r._held = {build.width_bucket(build.DP_MAX_ROWS)}
    assert r.prepare(build.DP_MAX_ROWS)
    assert not r.prepare(build.DP_MAX_ROWS + 6)
    assert not r.prepare(288) and not r.prepare(384)


def test_dp_precompile_stops_at_dp_max_rows(monkeypatch):
    # The DP widths past DP_MAX_ROWS are not built at all (nor preloaded).
    monkeypatch.setattr(module, "LazyRunner", lambda *args: Mock())
    monkeypatch.setattr(module, "graph_widths", lambda config: [6, 96, 192, 288, 384])
    seen = []

    class Preloader:
        def __init__(self, plan, widths):
            seen.append(widths)

        def start(self):
            return self

    monkeypatch.setitem(
        sys.modules,
        "atom.models.deepseek_v41.mono.indexer_aot",
        types.SimpleNamespace(preloader=Preloader),
    )
    for dp, widest in ((True, DP_MAX_ROWS), (False, MAX_ROWS)):
        seen.clear()
        module.MonoIndexerModel(Model(), Model(), config(dp), key_plan(dp), object())
        assert seen == [[w for w in (6, 96, 192, 288, 384) if w <= widest]]


def test_v41_picks_use_the_prepared_width_independently_of_the_layers(
    dispatch_module, monkeypatch
):
    current = None
    verify = dispatch_module.MonoVerifyHead(lambda: current)
    hidden = torch.empty(12, 4)
    assert verify.sample_token_ids(hidden) is None
    current = SimpleNamespace(plan=SimpleNamespace(dp=1, max_rows=48), lm_head=None)
    assert not verify.samples_top_p(12)

    def layer_gate(*args, **kwargs):
        pytest.fail("scheduled picks consulted the layer gate")

    monkeypatch.setattr(dispatch_module, "step_supported", layer_gate)
    prepared = set()
    current.lm_head = SimpleNamespace(
        serves=prepared.__contains__,
        launch=lambda hidden: (
            "picks" if hidden.is_contiguous() else pytest.fail("noncontiguous picks")
        ),
    )
    assert verify.sample_token_ids(hidden) is None
    prepared.add(12)
    assert verify.sample_token_ids(hidden) == "picks"
    assert verify.sample_token_ids(torch.empty(4, 12).T) == "picks"
    assert verify.samples_top_p(12)
    assert verify.sample_token_ids(hidden[:6]) is None
