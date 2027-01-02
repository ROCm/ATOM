# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_PP_LAUNCH_LEAD, through ModelRunner's ring and its staging owners."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs


@pytest.mark.parametrize(
    "stages, lead, waits",
    [(4, 1, 1), (4, 3, 3), (4, 0, None), (4, None, None), (4, 4, None), (1, 1, None)],
)
def test_a_forward_waits_until_the_one_its_lead_before_has_begun(
    monkeypatch, stages, lead, waits
):
    """Before its host writes, for what that one marked behind its uploads. Its own
    slot's last forward, a whole ring before, has to be done all the same."""
    log = []

    def event():
        marks = ["never"]
        return SimpleNamespace(
            record=lambda stream=None: marks.append(now),
            synchronize=lambda: log.append(marks[-1]),
        )

    now = "init"
    monkeypatch.delenv("ATOM_PP_LAUNCH_LEAD", raising=False)
    if lead is not None:
        monkeypatch.setenv("ATOM_PP_LAUNCH_LEAD", str(lead))
    with atom_under_stubs() as load:
        runner_module = load("atom.model_engine.model_runner")
        monkeypatch.setattr("torch.cuda.Event", event)
        runner = object.__new__(runner_module.ModelRunner)
        runner.config = SimpleNamespace(pipeline_parallel_size=stages)
        runner.enforce_eager, runner.device = True, "cpu"
        runner.forward_vars = {"input_ids": 0, "decode_src": 0, "batch_info": 0}
        runner.tokenID_processor = SimpleNamespace()
        runner._init_forward_vars_ring()
        runner._init_h2d_publication()
        waited = []
        for step in range(12):
            log.clear()
            runner._advance_forward_vars()
            runner._gate_staging_reuse()
            waited.append(list(log))
            now = f"{step} begun"
            runner._mark_staging_h2d_enqueued()
            now = f"{step} done"
            runner._record_forward_vars_event()

    def mark(step, what):
        return f"{step} {what}" if step >= 0 else "init"

    for step, seen in enumerate(waited):
        slot = mark(step - stages, "done") if stages > 1 else mark(step - 1, "begun")
        assert seen == ([mark(step - waits, "begun"), slot] if waits else [slot])
