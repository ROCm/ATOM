# SPDX-License-Identifier: MIT
"""Native hook activation, layer ownership and prefill/width fallback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from atom.models.deepseek_v41.mono import decode_step
from atom.models.deepseek_v41.mono import indexer_dispatch as module
from atom.models.deepseek_v41.mono.config import indexer_enabled


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [SimpleNamespace(attn=SimpleNamespace(indexer=SimpleNamespace()))]
        self.calls = []
        self.layer = False
        self.fail = False

    def uses_layer_mono(self, *args):
        return self.layer

    def forward(self, ids, positions, **kwargs):
        self.calls.append(self.layers[0].attn.indexer._mono.runner.active)
        if self.fail:
            raise RuntimeError("forward failed")
        return ids + 1


def setup(monkeypatch):
    model = Model()
    runner = SimpleNamespace(active=False, begin_step=Mock())
    lazy = SimpleNamespace(runner=runner, ready=Mock(return_value=True))
    monkeypatch.setattr(module, "LazyRunner", lambda *args: lazy)
    md = SimpleNamespace(cache=object(), step=object(), engram_embeddings=None)
    monkeypatch.setattr(
        module, "get_forward_context", lambda: SimpleNamespace(attn_metadata=md)
    )
    monkeypatch.setattr(module, "step_supported", lambda *args, **kwargs: True)
    config = SimpleNamespace(
        max_model_len=8192,
        index_cache_dtype="fp4",
        index_cache_layout="mfma",
        enable_dp_attention=False,
    )
    return model, module.MonoIndexerModel(model, model, config), lazy, md


def test_hook_is_active_only_for_the_supported_forward(monkeypatch):
    raw, wrapped, lazy, md = setup(monkeypatch)
    ids = torch.arange(8)
    assert torch.equal(wrapped(ids, ids), ids + 1)
    assert raw.calls == [True]
    lazy.runner.begin_step.assert_called_once_with(8, md.cache, md.step)
    assert not lazy.runner.active
    raw.fail = True
    with pytest.raises(RuntimeError, match="forward failed"):
        wrapped(ids, ids)
    assert not lazy.runner.active


def test_dp_attention_keeps_rank_local_indexer_work(monkeypatch, gpu_module):
    # Attention DP ranks carry different requests and caches, so they cannot
    # exchange selections even if a TP process group exists for the FFN.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    monkeypatch.setattr(gpu_module, "bind_agreed", lambda bind, group: None)
    monkeypatch.setattr(gpu_module, "StepKernels", lambda *args: object())
    peers = Mock()
    monkeypatch.setattr(gpu_module, "owned_peer_buffer", peers)
    r = gpu_module.MonoIndexer(
        None, 163840, True, "mfma", object(), replicated=False, workspace=object()
    )
    assert r.world == 1 and r.rank == 0 and r._key(8).world == 1
    peers.assert_not_called()


def test_dp_attention_creates_the_indexer_without_a_collective(monkeypatch):
    # Under DP attention the ranks reach the indexer's first step apart (a
    # peer may sit in the MoE's EP collectives): its creation joins no group.
    import sys
    import types

    made = {}

    class Indexer:
        def __init__(self, *args, **kwargs):
            made.update(group=args[4], replicated=kwargs["replicated"])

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
        config = SimpleNamespace(
            max_model_len=8192,
            index_cache_dtype="fp4",
            index_cache_layout="mfma",
            enable_dp_attention=dp,
        )
        module.MonoIndexerModel(Model(), Model(), config)
        created[0]()
        assert made == {"group": group, "replicated": not dp}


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
        raw, None, plan, None, None, standalone_indexer=indexer_enabled(True, tp)
    )
    layer._mono = SimpleNamespace(ready=Mock(), runner=SimpleNamespace(forward=Mock()))
    cfg = SimpleNamespace(
        max_model_len=8192,
        index_cache_dtype="fp4",
        index_cache_layout="mfma",
        enable_dp_attention=False,
    )
    wrapped = module.MonoIndexerModel(layer, raw, cfg)
    ids = torch.arange(rows)
    assert torch.equal(wrapped(ids, ids), ids + 1)
    assert raw.calls == [True]
    layer._mono.ready.assert_not_called()
    layer._mono.runner.forward.assert_not_called()
    lazy.runner.begin_step.assert_called_once_with(rows, md.cache, md.step)
    assert not lazy.runner.active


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
        raw, None, plan, None, None, standalone_indexer=indexer_enabled(fp4, tp)
    )
    layer_run = Mock(side_effect=lambda ids, positions: ids + 2)
    layer._mono = SimpleNamespace(
        ready=Mock(return_value=True), runner=SimpleNamespace(forward=layer_run)
    )
    cfg = SimpleNamespace(
        max_model_len=8192,
        index_cache_dtype="fp4",
        index_cache_layout="mfma",
        enable_dp_attention=False,
    )
    wrapped = module.MonoIndexerModel(layer, raw, cfg)
    ids = torch.arange(rows)
    assert torch.equal(wrapped(ids, ids), ids + 2)
    assert raw.calls == []
    layer_run.assert_called_once()
    lazy.ready.assert_not_called()
    lazy.runner.begin_step.assert_not_called()


@pytest.fixture
def gpu_module():
    pytest.importorskip("aiter")
    pytest.importorskip("flydsl")
    from atom.models.deepseek_v41.mono import indexer

    return indexer


@pytest.fixture
def dispatch_module(monkeypatch):
    import sys
    import types

    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        for mod, cls, plan in (
            ("runner", "V41MonoDecodeRunner", "target_plan"),
            ("draft_runner", "DraftMonoRunner", "draft_plan"),
        ):
            stub = types.ModuleType(f"atom.models.deepseek_v41.mono.{mod}")
            setattr(stub, cls, object)
            setattr(stub, plan, lambda *args: SimpleNamespace(tp=4, dp=1, max_rows=48))
            monkeypatch.setitem(sys.modules, stub.__name__, stub)
        yield load("atom.models.deepseek_v41.mono.dispatch")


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
    assert indexer_enabled(True, tp, dp_ranks=dp) == default_on
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "1")
    assert indexer_enabled(True, tp, dp_ranks=dp) == eligible
    assert not indexer_enabled(False, tp, dp_ranks=dp)
    monkeypatch.setenv("ATOM_DSV41_MONO_INDEXER", "0")
    assert not indexer_enabled(True, tp, dp_ranks=dp)


@pytest.mark.parametrize("rows,accepted", [(64, True), (65, False)])
def test_decode_row_limit(monkeypatch, rows, accepted):
    context = SimpleNamespace(is_prefill=False, running_tokens_are_unified=True)
    step = SimpleNamespace(decode=True, running_tokens=rows)
    forward = SimpleNamespace(
        context=context, ubatch_slices=None, attn_metadata=SimpleNamespace(step=step)
    )
    monkeypatch.setattr(decode_step, "get_forward_context", lambda: forward)
    assert decode_step.step_supported(torch.arange(rows), None, max_rows=64) is accepted


@pytest.mark.parametrize("tp,dp", [(4, 0), (1, 2)])
def test_workspace_is_shared_at_install_before_any_decode(
    monkeypatch, dispatch_module, tp, dp
):
    import sys
    import types

    dispatch = dispatch_module
    raw = Model()
    workspace = object()
    create = Mock(return_value=workspace)
    stub = types.ModuleType("atom.models.deepseek_v41.mono.indexer_workspace")
    stub.IndexerWorkspace = create
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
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
    cfg = SimpleNamespace(
        max_model_len=163840,
        index_cache_dtype="fp4",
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
    # a DP attention rank's indexer is its own (world 1), DP_MAX_ROWS wide
    from atom.mono.dsa_indexer.build import DP_MAX_ROWS, MAX_ROWS

    create.assert_called_once_with(
        raw, 163840, 1 if dp else tp, DP_MAX_ROWS if dp else MAX_ROWS
    )
    assert layer.call_args.kwargs["standalone_indexer"] is True
    assert hook.call_args.kwargs["workspace"] is workspace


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
    import sys
    import types

    import atom.models.deepseek_v41.mono.indexer_dispatch as fresh

    dispatch = dispatch_module
    raw = Model()
    workspace = object()
    create = Mock(return_value=workspace)
    stub = types.ModuleType("atom.models.deepseek_v41.mono.indexer_workspace")
    stub.IndexerWorkspace = create
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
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
        from atom.mono.dsa_indexer.build import DP_MAX_ROWS

        create.assert_called_once_with(raw, 163840, 1, DP_MAX_ROWS)
        wrapped, actual_model, actual_config = hook.call_args.args
        assert isinstance(wrapped, fresh.NativeDecodeModel)
        assert actual_model is raw and actual_config is cfg
        assert not wrapped.uses_layer_mono(None, None)
        assert hook.call_args.kwargs["workspace"] is workspace
    else:
        # the layers' own refusal: the native model, no indexer
        assert got is raw
        create.assert_not_called()
        hook.assert_not_called()


def test_rank_local_indexer_serves_up_to_dp_max_rows(gpu_module):
    # DP attention: a rank's standalone indexer takes steps up to DP_MAX_ROWS
    # rows (their coarse width held); wider ones run the native indexer.
    from atom.mono.dsa_indexer import build

    r = object.__new__(gpu_module.MonoIndexer)
    r.max_rows, r.bucketed, r._frozen = build.DP_MAX_ROWS, True, True
    r._held = {build.width_bucket(build.DP_MAX_ROWS)}
    assert r.prepare(build.DP_MAX_ROWS)
    assert not r.prepare(build.DP_MAX_ROWS + 6)
    assert not r.prepare(288) and not r.prepare(384)


def test_dp_precompile_stops_at_dp_max_rows(monkeypatch):
    # The DP widths past DP_MAX_ROWS are not built at all (nor preloaded).
    from atom.mono.dsa_indexer.build import DP_MAX_ROWS, MAX_ROWS

    monkeypatch.setattr(module, "LazyRunner", lambda *args: Mock())
    monkeypatch.setattr(module, "graph_widths", lambda config: [6, 96, 192, 288, 384])
    seen = []
    monkeypatch.setattr(
        module, "_start_preloader", lambda raw, cfg, ws, widths: seen.append(widths)
    )
    for dp, widest in ((True, DP_MAX_ROWS), (False, MAX_ROWS)):
        seen.clear()
        config = SimpleNamespace(
            max_model_len=8192,
            index_cache_dtype="fp4",
            index_cache_layout="mfma",
            enable_dp_attention=dp,
        )
        module.MonoIndexerModel(Model(), Model(), config)
        assert seen == [[w for w in (6, 96, 192, 288, 384) if w <= widest]]
