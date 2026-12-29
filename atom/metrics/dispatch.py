# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How each real forward ran: replayed from a captured CUDA graph or eagerly.

The runner decides per step (`ForwardMode.decide` for the target, the draft
pass's own recordings for the drafter); this counts the outcome, so "no eager
decode steps" is read off the server's /metrics instead of inferred from a
batch-size histogram and the capture ladder. TP rank 0 of each PP stage
records, labelled by `pp_rank`, so one stage's count is steps, not steps times
ranks. A draft observation is one proposal, not one draft pass; its
`cudagraph="true"` covers only the drafter's declared passes; draft work
outside them is not covered by the label and may run eagerly (for example
`EagleProposer`'s first step with `mtp_k >= 2`; `DSparkProposer.compute_draft_kv`
replays its own recordings where the draft supports them).
"""

from prometheus_client import Counter

_MODELS = ("target", "draft")
_PHASES = ("prefill", "decode")
_GRAPH = ("true", "false")


class ForwardDispatchMetrics:
    def __init__(self, *, dp_rank=0, pp_rank=0, engine_role="default", registry=None):
        self.steps = Counter(
            "atom:forward_steps",
            "Real forwards by model (target forward, or one draft proposal), "
            "step phase and whether they replayed a captured CUDA graph (for a "
            "draft: every declared pass; draft work outside them is not "
            "covered and may run eagerly); "
            "excludes dummy DP steps and steps a whole-step override served.",
            ["dp_rank", "pp_rank", "engine_role", "model", "phase", "cudagraph"],
            registry=registry,
        )
        # Every series exists from startup, so a zero reads as zero, not absent.
        self._series = {
            (model, phase, graph): self.steps.labels(
                str(dp_rank), str(pp_rank), engine_role, model, phase, graph
            )
            for model in _MODELS
            for phase in _PHASES
            for graph in _GRAPH
        }

    def record(self, model: str, is_prefill: bool, cudagraph: bool) -> None:
        self._series[
            (
                model,
                "prefill" if is_prefill else "decode",
                "true" if cudagraph else "false",
            )
        ].inc()
