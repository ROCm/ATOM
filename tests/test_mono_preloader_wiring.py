# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every mono runner's preloader reaches its ``StepKernels``: V4.1's target
and DSpark draft's from ``install_mono_decode`` through their models
(``MonoDecodeModel``, ``MonoDraftModel``) and runners, Kimi-K3's,
MiniMax-M3's and the standalone DSA indexer's from their bind
(``runner_aot.start``). A hop dropped keeps the output right and traces every
step where the runner is created again: only a start's time shows it. The
runners are made with their bind stubbed, or without their ``__init__``, and
bound on stand-ins, against AITER's and FlyDSL's: nothing launches."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs, stubbed_flydsl


@pytest.fixture
def load(monkeypatch):
    """The modules under test against the stand-ins, dropped again after the
    test. Their kernel modules register their build keys' builders at import
    (``runtime.kernels.builds``, once a key type), so each test registers into
    a copy of the registry (as tests/test_deepseek_v41_mono_indexer_dispatch.py's
    ``indexer_module``)."""
    from atom.mono.runtime import kernels

    monkeypatch.setattr(kernels, "_BINDINGS", dict(kernels._BINDINGS))
    with atom_under_stubs() as load, stubbed_flydsl():
        yield load


class Recorded:
    """A stand-in class that keeps the arguments it was made with."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.write_context = None


def _record_step_kernels(monkeypatch, module):
    """``module``'s ``StepKernels`` recorded, its mailboxes none."""
    monkeypatch.setattr(module, "StepKernels", Recorded)
    monkeypatch.setattr(module, "StepMailboxes", lambda *args, **kwargs: None)


@pytest.mark.parametrize("draft_kv,width", [("bf16", 5), ("fp8", 5), ("bf16", 6)])
@pytest.mark.parametrize("standalone", [False, True])
def test_v41_install_starts_one_preloader_for_the_target_and_the_draft(
    load, monkeypatch, standalone, draft_kv, width
):
    module = load("atom.models.deepseek_v41.mono.dispatch")
    aot = load("atom.models.deepseek_v41.mono.runner_aot")
    gfx1250 = load("atom.models.deepseek_v41.mono.gfx1250")

    def plan(name):
        return lambda *args: SimpleNamespace(name=name, tp=2, dp=1)

    started = []

    def start(config, runners):
        started.append(runners)
        return "preloader"

    monkeypatch.setattr(aot, "start", start)
    # whether a runner's group can read its model's embedding from the peers
    monkeypatch.setattr(
        module, "peer_embedding_fits", lambda model, tp, dp: ("fits", model, tp, dp)
    )
    monkeypatch.setattr(gfx1250, "enabled", lambda: False)
    monkeypatch.setattr(module, "dp_attention_ranks", lambda config: 1)
    monkeypatch.setattr(module, "_standalone_indexer", lambda *args: standalone)
    monkeypatch.setattr(module, "_index_deployment", lambda *args: (None, "index"))
    monkeypatch.setattr(module, "_with_indexer", lambda decoder, *args: decoder)
    monkeypatch.setattr(module, "config_refusal", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "atom_refusal", lambda config: None)
    monkeypatch.setattr(module, "target_plan", plan("target"))
    monkeypatch.setattr(module, "draft_plan", plan("draft"))
    monkeypatch.setattr(module, "DerivedWeights", lambda **kwargs: None)
    monkeypatch.setattr(module, "_takes_weight_updates", lambda config: False)
    monkeypatch.setattr(module.hi_gate, "decide", lambda *args: False)
    monkeypatch.setattr(module, "MonoDecodeModel", Recorded)
    monkeypatch.setattr(module, "MonoDraftModel", Recorded)
    gpu = SimpleNamespace(gpu=None)
    staged = {"outputs": None, "temperatures": gpu, "top_ps": gpu, "input_ids": gpu}
    builder = SimpleNamespace(model_runner=SimpleNamespace(forward_vars=staged))
    draft = SimpleNamespace(block_backbone=None, draft_kv_dtype=draft_kv, block_size=5)
    drafter = SimpleNamespace(model=draft, draft_tokens_per_seq=width)
    model = object()
    decoder = module.install_mono_decode(
        model, object(), drafter, metadata_builder=builder
    )
    [runners] = started
    (plan_of, fits, serves), *drafted = runners
    assert plan_of.name == "target" and fits == ("fits", model, 2, 1)
    # the target's widths the native layers take are not preloaded: at TP2,
    # those from 40 rows with the standalone indexer (``layer_rows_supported``)
    assert serves(39) and serves(40) == (not standalone)
    assert decoder.kwargs["preloader"] == "preloader"
    if draft_kv == "fp8" or width != draft.block_size:
        # its blocks stay on the native path (``draft_blocks_served``): an FP8
        # draft KV, or blocks of other than its ``block_size`` rows (the
        # proposer's ``draft_tokens_per_seq``)
        assert drafted == []
        assert drafter.model.args[3] is None
        return
    [(plan_of, fits, serves)] = drafted
    assert plan_of.name == "draft" and fits == ("fits", draft, 2, 1)
    assert serves is None
    # the target's preloader, both runners' keys in it
    assert drafter.model.args[3] == "preloader"


@pytest.mark.parametrize(
    "draft_kv,num_draft", [("bf16", None), ("bf16", 5), ("fp8", None), ("bf16", 6)]
)
def test_v41_draft_takes_on_mono_only_the_blocks_its_preload_holds(
    load, monkeypatch, draft_kv, num_draft
):
    """``MonoDraftModel.block_backbone`` runs a block on the mono kernels
    exactly where the install preloads the draft's (``draft_blocks_served``):
    blocks of its ``block_size`` rows a request (``num_draft`` None: that
    size), a BF16 draft KV."""
    module = load("atom.models.deepseek_v41.mono.dispatch")
    monkeypatch.setattr(module, "pass_scheduled_tokens_gpu", lambda rows: rows)
    native = SimpleNamespace(
        block_size=5,
        draft_kv_dtype=draft_kv,
        block_backbone=lambda ids, positions, num_draft: "native",
    )
    draft = module.MonoDraftModel(native, SimpleNamespace(max_rows=40, block_rows=5))
    draft._mono = SimpleNamespace(
        ready=lambda rows: True,
        runner=SimpleNamespace(backbone=lambda ids, positions, scheduled: "mono"),
    )
    ids = SimpleNamespace(numel=lambda: 2)
    width = native.block_size if num_draft is None else num_draft
    served = module.draft_blocks_served(native, width)
    assert served == (draft_kv == "bf16" and width == 5)
    assert draft.block_backbone(ids, None, num_draft) == (
        "mono" if served else "native"
    )


def test_v41_model_routes_the_rows_its_preload_takes(load):
    module = load("atom.models.deepseek_v41.mono.dispatch")
    plan = SimpleNamespace(tp=2, dp=1, max_rows=48, block_rows=0)
    model = module.MonoDecodeModel(
        None, None, plan, None, None, derived=object(), index_workspace=object()
    )
    rows = (39, 40, 48)
    routed = [model.layer_rows_supported(r) for r in rows]
    assert routed == [module.layer_rows_supported(plan, r, True) for r in rows]
    assert routed == [True, False, False]


def test_v41_models_hand_their_preloader_to_their_runners(load, monkeypatch):
    module = load("atom.models.deepseek_v41.mono.dispatch")
    monkeypatch.setattr(module, "V41MonoDecodeRunner", Recorded)
    monkeypatch.setattr(module, "DraftMonoRunner", Recorded)
    plan = SimpleNamespace(max_rows=40, block_rows=5)
    model = module.MonoDecodeModel(
        None, None, plan, None, None, derived=object(), preloader="target"
    )
    assert model._mono._create().kwargs["preloader"] == "target"
    draft = module.MonoDraftModel(None, plan, object(), "draft")
    assert draft._mono._create().args[3] == "draft"


def test_v41_runners_keep_their_preloader(load, monkeypatch):
    runner = load("atom.models.deepseek_v41.mono.runner")
    draft = load("atom.models.deepseek_v41.mono.draft_runner")
    target = runner.V41MonoDecodeRunner
    monkeypatch.setattr(target, "_bind_agreed", lambda self, bind: None)
    # the bind (stubbed) sets it
    monkeypatch.setattr(target, "_eplb_follow", None, raising=False)
    made = target(None, None, SimpleNamespace(), None, None, preloader="target")
    assert made.preloader == "target"
    plan = SimpleNamespace(block_rows=5)
    assert draft.DraftMonoRunner(None, plan, None, "draft").preloader == "draft"


def test_v41_runner_binds_its_step_kernels_on_its_preloader(load, monkeypatch):
    module = load("atom.models.deepseek_v41.mono.runner")
    _record_step_kernels(monkeypatch, module)
    monkeypatch.setattr(module, "_ROW_BUFFERS", ())
    monkeypatch.setattr(module, "replace", lambda plan, **changes: plan)
    runner = object.__new__(module.V41MonoDecodeRunner)
    runner._place_index_outputs = lambda plain: None
    runner.peers = SimpleNamespace(check_ranks=lambda *args: None)
    runner.plan = SimpleNamespace(
        max_rows=8,
        kernels=None,
        post_key=lambda rows: SimpleNamespace(peer_ranks=()),
    )
    runner.embed_peer = runner.scratch = None
    runner._launch_scratch = lambda: ()
    runner._audit_bound = lambda: None
    runner.debug = False
    runner.preloader = "target"
    runner._bind_after_handshake({}, "group")
    assert runner.kernels.args[1] == "group" and runner.kernels.args[4] == "target"


def test_k3_runner_binds_its_step_kernels_on_its_preloader(load, monkeypatch):
    module = load("atom.models.kimi_k3.mono.runner")
    _record_step_kernels(monkeypatch, module)
    monkeypatch.setattr(
        module.runner_aot, "start", lambda plan, rows: ("k3", plan, rows)
    )
    runner = object.__new__(module.K3MonoDecodeRunner)
    runner.peers = SimpleNamespace(plain=None)
    runner.scratch = runner.queue = runner.ix = None
    runner.plan = SimpleNamespace(kernels=None)
    runner.max_rows = 64
    runner.debug = False
    runner._bind_after_handshake("group")
    assert runner.kernels.args[4] == ("k3", runner.plan, 64)


def test_m3_runner_binds_its_step_kernels_on_its_preloader(load, monkeypatch):
    module = load("atom.models.minimax_m3.mono.runner")
    _record_step_kernels(monkeypatch, module)
    monkeypatch.setattr(module.runner_aot, "start", lambda plan: ("m3", plan))
    runner = object.__new__(module.MonoDecodeRunner)
    runner.peers = None
    runner.fused_shared = next(iter(module.SCRATCH_OF))
    runner.attn_mxfp8 = runner.debug = False
    runner.scratch1 = runner.scratch4 = range(1 << 40)
    runner.plan = SimpleNamespace(kernels=None)
    runner._bind_after_handshake("group")
    assert runner.kernels.args[4] == ("m3", runner.plan)


def test_dsa_indexer_runner_binds_its_step_kernels_on_its_preloader(load, monkeypatch):
    module = load("atom.mono.dsa_indexer.runner")
    _record_step_kernels(monkeypatch, module)
    monkeypatch.setattr(module.runner_aot, "start", lambda runner: ("dsa", runner))
    runner = object.__new__(module.IndexerRunner)
    runner.peers = SimpleNamespace(plain=None)
    runner.scratch = None
    runner.attach = lambda *args: None
    runner._bind_after_handshake("group")
    assert runner.kernels.args[4] == ("dsa", runner)
