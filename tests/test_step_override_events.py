# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The runner's events handed to a model that watches its own steps
(ATOM_STEP_OVERRIDE_EVENTS): which runner hands them, and that what the model
uploads for a step lies ahead of the completion that covers it."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def mod():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


class _Reached(Exception):
    pass


def _runner(mod, *, slots=1, override=True):
    model = mod.StepOverrideModel()
    model.stage_step = mock.Mock()
    owner = SimpleNamespace(completion=object())
    return SimpleNamespace(
        model=model,
        _step_override=model.step_override if override else None,
        h2d_owner=owner,
        _h2d_owners=[owner] * slots,
        forward_done_event=object(),
        tokenID_processor=SimpleNamespace(async_copy_stream=object()),
    )


def _hand(mod, monkeypatch, runner, on=True):
    monkeypatch.setattr(mod.envs, "ATOM_STEP_OVERRIDE_EVENTS", on, raising=False)
    return mod.ModelRunner._hand_step_events(runner)


def test_the_model_gets_both_events_and_the_copies_stream(mod, monkeypatch):
    runner = _runner(mod)
    assert _hand(mod, monkeypatch, runner) is runner.model.stage_step
    assert runner.model.inputs_ready is runner.h2d_owner.completion
    assert runner.model.outputs_ready is runner.forward_done_event
    assert runner.model.copy_stream is runner.tokenID_processor.async_copy_stream


@pytest.mark.parametrize(
    "case,on", [({}, False), ({"slots": 2}, True), ({"override": False}, True)]
)
def test_otherwise_it_gets_none(mod, monkeypatch, case, on):
    runner = _runner(mod, **case)
    assert _hand(mod, monkeypatch, runner, on) is None
    assert runner.model.inputs_ready is runner.model.outputs_ready is None
    assert runner.model.copy_stream is None


@pytest.mark.parametrize(
    "beside", [None, "ATOM_STAGE_BESIDE_DRAFT", "ATOM_STEP_OVERRIDE_EVENTS"]
)
def test_the_stagings_end_is_an_event_where_a_stream_waits_for_it(
    mod, monkeypatch, beside
):
    """ATOM_STAGING_DONE_WORD: the word is for the host alone."""
    word = "ATOM_STAGING_DONE_WORD"
    for name in (word, "ATOM_STAGE_BESIDE_DRAFT", "ATOM_STEP_OVERRIDE_EVENTS"):
        monkeypatch.setattr(mod.envs, name, name in (word, beside), raising=False)
    monkeypatch.setattr(torch.cuda, "Event", lambda: "an event")
    monkeypatch.setattr(
        "atom.utils.host_words.coherent_words",
        lambda count: torch.zeros(count, dtype=torch.int64),
    )
    config = SimpleNamespace(pipeline_parallel_size=1)
    runner = SimpleNamespace(config=config, forward_vars={})
    mod.ModelRunner._init_forward_vars_ring(runner)
    done = runner._stage_h2d_done
    assert (done == "an event") is (beside is not None)
    assert beside or done.event == "an event"


@pytest.mark.parametrize("on", [True, False])
def test_the_models_upload_is_ahead_of_the_completion(mod, on):
    events, batch = [], SimpleNamespace(structured_requests=None, required_channel=None)
    runner = mock.MagicMock(profiler=None)
    inputs = (torch.zeros(1), None, None, None, True, False)

    def log(name, result=None):
        return lambda *a: events.append(name) or result

    def run_model(*a):
        events.append("run")
        raise _Reached

    runner._gate_staging_reuse.side_effect = log("gate")
    runner.prepare_model.side_effect = log("prepare", inputs)
    runner._stage_step = mock.Mock(side_effect=log("model's")) if on else None
    runner._mark_staging_h2d_enqueued.side_effect = log("completion")
    runner.run_model.side_effect = run_model
    context = SimpleNamespace(spec_decode_metadata=None)
    with (
        mock.patch.object(mod, "get_forward_context", lambda: context),
        pytest.raises(_Reached),
    ):
        mod.ModelRunner.forward(runner, batch)
    staged = ["model's"] if on else []
    assert events == ["gate", "prepare", *staged, "completion", "run"]
    if on:
        runner._stage_step.assert_called_once_with(batch)
