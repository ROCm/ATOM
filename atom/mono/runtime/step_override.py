# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A model that can run a whole decode step itself: the target forward, sampling, verification and the next drafts."""


class StepOverrideModel:
    """Base of a mono routing wrapper whose runner serves whole decode steps.

    ``ModelRunner.__init__`` binds the model's runner once (``bind_runner``) and, where the subclass overrides it,
    its optional ``prepare_step`` hook. ``ModelRunner.run_model`` offers it each decode step (``step_override``),
    replayed by a graph or run eagerly; a prefill, a dummy step and a graph capture are never offered. It returns
    None and the production path runs, or the step's served outputs:

    * ``verify_outputs(bs)``, the rejection sampler's ``(output_token_ids [bs, k + 1], verdict [3, bs])``;
    * ``output_stream``, the stream those outputs are ready on (the output copy waits for it, not for whatever the
      model queued after them);
    * ``served_draft_ids(bs)``, optional: when the served step produced its next step's drafts itself, the value
      ``ModelRunner._draft_or_commit`` hands postprocess in place of the production drafter's ``propose`` +
      ``tokenIDProcessor.prepare_draft_ids`` (the step's draft-token result, e.g. the host rows the token processor
      stages). A served step without this method keeps the production drafter path for its drafts.
    """

    def bind_runner(self, runner) -> None:
        """``ModelRunner.__init__``'s one-time binding of this model to its runner (before the verify head is bound).
        The override keeps the runner for its step hooks instead of reaching through a metadata builder. Default:
        nothing.
        """

    def prepare_step(self, batch, forward_mode):
        """``ModelRunner.prepare_model``, right after the step's shape and DP sync are settled, before any of the
        production input staging. Return None to run that staging unchanged, or the step's prepared inputs
        ``(input_ids, temperatures, top_ks, top_ps, all_greedy, needs_independent_noise)`` after installing the
        step's ``ForwardContext`` (and ``runner.spec_status_deferred``) itself: the step then skips all of
        ``prepare_model``'s staging (sampling, input ids, attention metadata, the H2D uploads they publish).
        Default: None.
        """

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
