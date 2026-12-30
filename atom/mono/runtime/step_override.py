# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A model that can run a whole decode step itself: the target forward, sampling, verification and the next drafts."""


class StepOverrideModel:
    """Base of a mono routing wrapper whose runner serves whole decode steps.

    ``ModelRunner.run_model`` offers it each decode step (``step_override``). It returns None and the production path
    runs, or the step's served outputs: ``verify_outputs(bs)``, the rejection sampler's ``(output_token_ids [bs, k + 1],
    verdict [3, bs])``, and ``output_stream``, the stream those outputs are ready on (the output copy waits for it, not
    for whatever the model queued after them)."""

    # ``ModelRunner``'s own events, handed over once under ``ATOM_STEP_OVERRIDE_EVENTS`` (else None): what a model
    # sends or reads beside a step waits for them on another stream, so it records none on the step's stream.
    inputs_ready = None  # behind a forward's staged inputs, ahead of its first launch
    outputs_ready = None  # behind a forward's outputs, ahead of ``settle_outputs``
    copy_stream = None  # where the runner's copies of those outputs to the host wait for them: one more stream that
    # is blocked at the same event slows the step's own launches

    def step_override(self, input_ids, running_bs: int, batch):
        raise NotImplementedError

    def stage_step(self, batch) -> None:
        """``ModelRunner.forward``, where the events are handed over: the step's inputs are staged, their completion is
        not recorded yet. What the model itself uploads for the step goes up here on the current stream: ``inputs_ready``
        covers it, and the next call comes only behind that event."""

    def settle_outputs(self, deferred: bool) -> None:
        """``ModelRunner.postprocess``, just before it hands token ids out (every forward, served by this model or
        not): raise if the step those ids belong to is known to be invalid -- the previous forward's when ``deferred``
        (the ids are handed out a forward late), this one's otherwise. The default has nothing to check.
        """
