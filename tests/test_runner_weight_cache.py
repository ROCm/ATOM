# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A runner beside a weight cache daemon: where its model and drafter come
from, and what it answers the daemon's `stop`, `load` and `restore`
(`EngineUtilityHandler._handle_weights_stopped`, `_handle_weights_in_use`)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def stack():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture
def module(stack):
    return stack("atom.model_engine.model_runner")


def _runner():
    return SimpleNamespace(device=0)


def test_a_model_is_its_daemons_or_else_read_from_the_checkpoint(module, monkeypatch):
    load = module.ModelRunner._build_and_load_model
    runner = SimpleNamespace(rank=0, rank_name="rank 0")
    config = SimpleNamespace(model="m", load_dummy=None)
    cached, built, read, hooked = object(), object(), [], []
    monkeypatch.setattr(module, "build_model", lambda *a: built)
    monkeypatch.setattr(module, "load_weights", lambda m, c: read.append(m) or {"w"})
    monkeypatch.setattr(module, "run_post_load_hooks", hooked.append)
    monkeypatch.setattr(module, "load_from_cache", lambda *a, rank: cached)
    # The cache ran its modules' post-load hooks as it mapped them.
    assert load(runner, config, None, "cpu") is cached and not read and not hooked
    # None it can use (its launch has no daemon, or one that does not fit):
    # read from the checkpoint, whose names are kept.
    monkeypatch.setattr(module, "load_from_cache", lambda *a, rank: None)
    assert load(runner, config, None, "cpu") is built and read == [built]
    assert runner._checkpoint_param_names == {"w"} and hooked == [built]


def test_a_drafter_is_its_daemons_or_else_read_from_the_checkpoint(module, monkeypatch):
    load = module.ModelRunner._build_and_load_drafter
    method = SimpleNamespace(method="mtp")
    runner = SimpleNamespace(
        rank=0,
        rank_name="rank 0",
        device="cpu",
        model="target",
        config=SimpleNamespace(speculative_config=method),
    )
    cached, read, hooked = object(), [], []
    built = SimpleNamespace(load_model=read.append, model="its model")
    monkeypatch.setattr(module, "construct_drafter", lambda *a: built)
    monkeypatch.setattr(module, "run_post_load_hooks", hooked.append)
    monkeypatch.setattr(module, "load_drafter_from_cache", lambda *a, rank: cached)
    assert load(runner) is cached and not read and not hooked
    monkeypatch.setattr(module, "load_drafter_from_cache", lambda *a, rank: None)
    assert load(runner) is built and read == ["target"] and hooked == ["its model"]


class _Hooked(torch.nn.Module):
    def post_load(self):  # a module's hook (`export.run_post_load_hooks`)
        pass


class _InPlace(_Hooked):
    post_load_in_place = True  # its owner: the hook rewrites what it keeps


def _model(kind=torch.nn.Identity) -> torch.nn.Module:
    """A model with one module of ``kind``: without a post-load hook, with one
    (`_Hooked`), or with one declared to run again in place (`_InPlace`)."""
    return torch.nn.Sequential(kind())


_HOOK = "a load leaves it (no post_load_in_place on _Hooked)"


@pytest.mark.parametrize(
    "why, mono, model, draft",
    [
        (None, "0", torch.nn.Identity, None),
        ("mono kernels may serve", "1", _InPlace, _InPlace),
        (None, "0", _InPlace, _InPlace),
        (_HOOK, "0", _Hooked, None),
        (_HOOK, "0", _Hooked, _InPlace),
        (_HOOK, "0", _InPlace, _Hooked),
    ],
)
def test_a_runner_takes_other_weights_unless_something_of_its_would_stay(
    module, monkeypatch, why, mono, model, draft
):
    # Asked of mono, and of the model's and the drafter's post-load hooks; not
    # of the attention backend, whose tables stay as read at launch.
    monkeypatch.setenv("ATOM_MONO_ENABLE", mono)
    runner = SimpleNamespace(model=_model(model))
    if draft is not None:
        runner.drafter = SimpleNamespace(model=_model(draft))
    said = module.ModelRunner.other_weights_refusal(runner)
    assert said is None if why is None else why in said


def test_a_runner_with_weights_in_12_bits_takes_no_others(module, monkeypatch):
    # They are made of the weights once, at start (`stream_gemm.nf12_weights`).
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    runner = SimpleNamespace(model=_model())
    for value, why in (("0", None), ("1", "12 bits"), ("2", "12 bits")):
        monkeypatch.setenv("ATOM_STREAM_GEMM_NF12", value)
        said = module.ModelRunner.other_weights_refusal(runner)
        assert said is None if why is None else why in said


def test_a_hook_runs_again_in_place_only_where_its_class_says_so(stack):
    export = stack("atom.model_loader.weight_cache.export")
    inner = torch.nn.Sequential(_Hooked(), _Hooked(), torch.nn.Identity())
    said = export.post_load_refusal(torch.nn.Sequential(_InPlace(), inner))
    # By class, each once; a declared hook and a module without one say nothing.
    assert said.endswith(_HOOK)
    assert export.post_load_refusal(_model(_InPlace)) is None
    assert export.post_load_refusal(_model()) is None


def test_a_checkpoints_drafter_this_rank_read_from_disk_takes_no_other_weights(
    stack, module, monkeypatch
):
    # The client's own answer: what `load_drafter_from_cache` leaves where a
    # drafter from the model's checkpoint was read from disk here.
    client = stack("atom.model_loader.weight_cache.client")
    assert module.disk_drafter_refusal is client.disk_drafter_refusal
    why = "its drafter comes from the model's checkpoint and was loaded from disk"
    monkeypatch.setattr(client, "_disk_drafter", why)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    runner = SimpleNamespace(model=_model(), drafter=SimpleNamespace(model=_model()))
    assert module.ModelRunner.other_weights_refusal(runner) == why


@pytest.mark.parametrize(
    "method, with_draft, standalone",
    [
        ("mtp", False, False),
        ("dspark", False, False),  # a DSpark draft inside the model's checkpoint
        ("dspark", True, True),  # one given with --draft-model
        ("eagle3", False, True),
    ],
)
def test_a_drafter_is_a_checkpoint_of_its_own_or_inside_the_models(
    stack, method, with_draft, standalone
):
    # One rule for where the drafter's load reads it and for what a `load` writes.
    spec = object.__new__(stack("atom.config").SpeculativeConfig)
    spec.method = method
    spec.draft_model_hf_config = SimpleNamespace(dspark_with_draft=with_draft)
    assert spec.standalone_checkpoint() is standalone


def test_a_stop_waits_for_what_the_rank_sent_to_its_device(module, monkeypatch):
    waited = []
    monkeypatch.setattr(module.torch.cuda, "synchronize", waited.append)
    # Asked of every runner, also one that could take no other weights.
    module.ModelRunner.await_forwards(_runner())
    assert waited == [0]


def test_a_restore_reaches_eplb(module, monkeypatch):
    monkeypatch.setattr(module, "restore_eplb_placement", lambda: ["EPLB: back"])
    assert module.ModelRunner.undo_weight_changes(_runner()) == ["EPLB: back"]


def test_a_load_reaches_eplb_then_the_post_load_hooks_of_the_model_and_the_drafter(
    module, monkeypatch
):
    did = []
    monkeypatch.setattr(module, "reset_eplb_placement", lambda: did.append("reset"))
    monkeypatch.setattr(_Hooked, "post_load", lambda self: did.append(self))
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    target, draft = _model(_InPlace), _model(_InPlace)
    runner = SimpleNamespace(model=target, drafter=SimpleNamespace(model=draft))
    # Hooks declared to run again in place: not refused, and run after the write.
    assert module.ModelRunner.other_weights_refusal(runner) is None
    module.ModelRunner.weights_changed(runner)
    # The hooks after EPLB's reset, the last write to the weights.
    assert did == ["reset", target[0], draft[0]]
    # A launch without a drafter: its runner has no such attribute.
    del did[:]
    module.ModelRunner.weights_changed(SimpleNamespace(model=target))
    assert did == ["reset", target[0]]
