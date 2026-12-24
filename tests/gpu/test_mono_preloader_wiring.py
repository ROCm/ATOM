# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every mono runner's preloader reaches its ``StepKernels``: V4.1's target
and DSpark draft's from ``install_mono_decode`` through their models
(``MonoDecodeModel``, ``MonoDraftModel``) and runners, Kimi-K3's,
MiniMax-M3's and the standalone DSA indexer's from their bind
(``runner_aot.start``). A hop dropped keeps the output right and traces every
step where the runner is created again: only a start's time shows it. The
runners are made without their ``__init__`` and bound on stand-ins: nothing
launches, but their imports probe the GPU's arch (aiter's triton ops), as
every runner test's here."""

from types import SimpleNamespace

import pytest

from atom.models.deepseek_v41.mono import dispatch as v41_dispatch
from atom.models.deepseek_v41.mono import draft_runner as v41_draft
from atom.models.deepseek_v41.mono import runner as v41_runner
from atom.models.deepseek_v41.mono import runner_aot as v41_aot
from atom.models.kimi_k3.mono import runner as k3_runner
from atom.models.kimi_k3.mono import runner_aot as k3_aot
from atom.models.minimax_m3.mono import runner as m3_runner
from atom.models.minimax_m3.mono import runner_aot as m3_aot
from atom.mono.dsa_indexer import runner as dsa_runner
from atom.mono.dsa_indexer import runner_aot as dsa_aot


class Recorded:
    """A stand-in class that keeps the arguments it was made with."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.write_context = None


@pytest.fixture
def step_kernels(monkeypatch):
    """The runner modules' ``StepKernels`` recorded, their mailboxes none."""
    for module in (v41_runner, k3_runner, m3_runner, dsa_runner):
        monkeypatch.setattr(module, "StepKernels", Recorded)
        monkeypatch.setattr(module, "StepMailboxes", lambda *args, **kwargs: None)


def test_v41_install_starts_a_preloader_for_the_target_and_the_draft(monkeypatch):
    def plan(name):
        return lambda *args: SimpleNamespace(name=name)

    started = []

    def start(plan, config, what):
        started.append((plan.name, what))
        return f"{plan.name} preloader"

    monkeypatch.setattr(v41_aot, "start", start)
    module = v41_dispatch
    monkeypatch.setattr(module, "dp_attention_ranks", lambda config: 1)
    monkeypatch.setattr(module, "_standalone_indexer", lambda *args: False)
    monkeypatch.setattr(module, "config_refusal", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "atom_refusal", lambda config: None)
    monkeypatch.setattr(module, "target_plan", plan("target"))
    monkeypatch.setattr(module, "draft_plan", plan("draft"))
    monkeypatch.setattr(module, "DerivedWeights", lambda **kwargs: None)
    monkeypatch.setattr(module, "_takes_weight_updates", lambda config: False)
    monkeypatch.setattr(module.hi_gate, "decide", lambda *args: False)
    monkeypatch.setattr(module, "MonoDecodeModel", Recorded)
    monkeypatch.setattr(module, "MonoDraftModel", Recorded)
    from atom.models.deepseek_v41.mono import gfx1250

    monkeypatch.setattr(gfx1250, "enabled", lambda: False)
    gpu = SimpleNamespace(gpu=None)
    staged = {"outputs": None, "temperatures": gpu, "top_ps": gpu, "input_ids": gpu}
    builder = SimpleNamespace(model_runner=SimpleNamespace(forward_vars=staged))
    drafter = SimpleNamespace(model=SimpleNamespace(block_backbone=None))
    decoder = module.install_mono_decode(
        object(), object(), drafter, metadata_builder=builder
    )
    assert started == [("target", "V4.1 mono"), ("draft", "V4.1 mono draft")]
    assert decoder.kwargs["preloader"] == "target preloader"
    assert drafter.model.args[3] == "draft preloader"


def test_v41_models_hand_their_preloader_to_their_runners(monkeypatch):
    monkeypatch.setattr(v41_dispatch, "V41MonoDecodeRunner", Recorded)
    monkeypatch.setattr(v41_dispatch, "DraftMonoRunner", Recorded)
    plan = SimpleNamespace(max_rows=40, block_rows=5)
    model = v41_dispatch.MonoDecodeModel(
        None, None, plan, None, None, derived=object(), preloader="target"
    )
    assert model._mono._create().kwargs["preloader"] == "target"
    draft = v41_dispatch.MonoDraftModel(None, plan, object(), "draft")
    assert draft._mono._create().args[3] == "draft"


def test_v41_runners_keep_their_preloader(monkeypatch):
    monkeypatch.setattr(
        v41_runner.V41MonoDecodeRunner, "_bind_agreed", lambda self, bind: None
    )
    plan = SimpleNamespace(block_rows=5)
    assert v41_draft.DraftMonoRunner(None, plan, None, "draft").preloader == "draft"


def test_v41_runner_binds_its_step_kernels_on_its_preloader(monkeypatch, step_kernels):
    monkeypatch.setattr(v41_runner, "_ROW_BUFFERS", ())
    monkeypatch.setattr(v41_runner, "replace", lambda plan, **changes: plan)
    runner = object.__new__(v41_runner.V41MonoDecodeRunner)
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


def test_k3_runner_binds_its_step_kernels_on_its_preloader(monkeypatch, step_kernels):
    monkeypatch.setattr(k3_aot, "start", lambda plan, rows: ("k3", plan, rows))
    runner = object.__new__(k3_runner.K3MonoDecodeRunner)
    runner.peers = SimpleNamespace(plain=None)
    runner.scratch = runner.queue = runner.ix = None
    runner.plan = SimpleNamespace(kernels=None)
    runner.max_rows = 64
    runner.debug = False
    runner._bind_after_handshake("group")
    assert runner.kernels.args[4] == ("k3", runner.plan, 64)


def test_m3_runner_binds_its_step_kernels_on_its_preloader(monkeypatch, step_kernels):
    monkeypatch.setattr(m3_aot, "start", lambda plan: ("m3", plan))
    runner = object.__new__(m3_runner.MonoDecodeRunner)
    runner.peers = None
    runner.fused_shared = next(iter(m3_runner.SCRATCH_OF))
    runner.attn_mxfp8 = runner.debug = False
    runner.scratch1 = runner.scratch4 = range(1 << 40)
    runner.plan = SimpleNamespace(kernels=None)
    runner._bind_after_handshake("group")
    assert runner.kernels.args[4] == ("m3", runner.plan)


def test_dsa_indexer_runner_binds_its_step_kernels_on_its_preloader(
    monkeypatch, step_kernels
):
    monkeypatch.setattr(dsa_aot, "start", lambda runner: ("dsa", runner))
    runner = object.__new__(dsa_runner.IndexerRunner)
    runner.peers = SimpleNamespace(plain=None)
    runner.scratch = None
    runner.attach = lambda *args: None
    runner._bind_after_handshake("group")
    assert runner.kernels.args[4] == ("dsa", runner)
