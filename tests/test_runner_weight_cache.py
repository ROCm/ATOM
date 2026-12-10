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


def _model(hooked: bool) -> torch.nn.Module:
    """A model one of whose modules has a post-load hook, or none."""
    return torch.nn.Sequential(_Hooked() if hooked else torch.nn.Identity())


@pytest.mark.parametrize(
    "why, mono, tables, hook",
    [
        (None, "0", False, False),
        ("mono kernels may serve", "1", False, False),
        ("tables it read from the checkpoint", "0", True, False),
        (None, "0", False, True),
    ],
)
def test_a_runner_takes_other_weights_unless_something_of_its_stays_as_it_was(
    module, monkeypatch, why, mono, tables, hook
):
    # Asked of the configuration (mono kernels may serve) and of the attention
    # backend (what it keeps of the checkpoint). Not of the model's post-load
    # hooks, which run again after the write (`weights_changed`), nor of a
    # drafter: its launch gets no other values.
    monkeypatch.setenv("ATOM_MONO_ENABLE", mono)
    runner = SimpleNamespace(
        attn_metadata_builder=SimpleNamespace(keeps_checkpoint_state=tables),
        model=_model(hook),
        drafter=SimpleNamespace(model=_model(True)),
    )
    said = module.ModelRunner.other_weights_refusal(runner)
    assert said is None if why is None else why in said


def test_a_builder_that_read_tables_from_the_checkpoint_says_so(stack):
    backend = stack("atom.model_ops.attentions.deepseek_v41.backend")
    builder = object.__new__(backend.DeepseekV41MetadataBuilder)
    builder.engram = None  # dummy weights, or a model without such tables
    assert not builder.keeps_checkpoint_state
    builder.engram = object()
    assert builder.keeps_checkpoint_state


def test_a_stop_waits_for_what_the_rank_sent_to_its_device(module, monkeypatch):
    waited = []
    monkeypatch.setattr(module.torch.cuda, "synchronize", waited.append)
    # Asked of every runner, also one that could take no other weights.
    module.ModelRunner.await_forwards(_runner())
    assert waited == [0]


def test_a_restore_and_a_load_reach_eplb_and_the_post_load_hooks(module, monkeypatch):
    did = []
    monkeypatch.setattr(module, "restore_eplb_placement", lambda: ["EPLB: back"])
    monkeypatch.setattr(module, "reset_eplb_placement", lambda: did.append("reset"))
    monkeypatch.setattr(_Hooked, "post_load", lambda self: did.append("hook"))
    assert module.ModelRunner.undo_weight_changes(_runner()) == ["EPLB: back"]
    # The hooks after EPLB: one may keep a copy that follows its placement.
    module.ModelRunner.weights_changed(SimpleNamespace(model=_model(True)))
    assert did == ["reset", "hook"]
