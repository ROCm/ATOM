# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A model that can run a whole decode step itself: the target forward, sampling, verification and the next drafts."""


class StepOverrideModel:
    """Base of a mono routing wrapper whose runner serves whole decode steps.

    ``ModelRunner.run_model`` offers it each decode step (``step_override``), replayed by a graph or run eagerly; a
    prefill, a dummy step and a graph capture are never offered. It returns None and the production path
    runs, or the step's served outputs: ``verify_outputs(bs)``, the rejection sampler's ``(output_token_ids [bs, k + 1],
    verdict [3, bs])``, and ``output_stream``, the stream those outputs are ready on (the output copy waits for it, not
    for whatever the model queued after them)."""

    def step_override(self, input_ids, running_bs: int, batch):
        raise NotImplementedError

    def startup(self, input_ids, attn_metadata) -> None:
        """``ModelRunner.capture_cudagraph`` hook, run after the captures: prepare the steps this model serves.
        ``attn_metadata``: a decode capture batch's metadata; ``input_ids``: the input-id buffer. Default: nothing.
        """

    def settle_outputs(self, deferred: bool) -> None:
        """``ModelRunner.postprocess``, just before it hands token ids out (every forward, served by this model or
        not): raise if the step those ids belong to is known to be invalid -- the previous forward's when ``deferred``
        (the ids are handed out a forward late), this one's otherwise. The default has nothing to check.
        """
