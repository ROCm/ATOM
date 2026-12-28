# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which Muse-Spark-Open forwards take the mono path.

The installer wraps the loaded model after load (``models.registry.mono_decode_installers``),
and every other attribute passes through to it.

The configuration is checked once (``config.config_refusal``). A step is then
routed only when it is one request's DSpark verify: one request
(``running_bs``), ``ROWS`` query rows for it (``max_seqlen_q``) and ``ROWS``
rows in all (``is_supported_decode_step``); a decode, not a draft pass, no TBO
micro-batches, no pipeline or embedding input. Every input read here is host
metadata every TP rank holds alike, and no tensor's value is read, so routing
never syncs and a graph capture keeps the decision its bucket was recorded
with.

The runner is created on the first routed step outside a capture
(``LazyRunner``).
"""

import logging
from collections import Counter

import torch
from torch import nn

from atom.models.muse_spark.mono.config import ROWS, config_refusal
from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.route import LazyRunner
from atom.mono.runtime.step_override import StepOverrideModel
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

WHAT = "Muse mono decode"


def is_supported_decode_step(
    num_tokens: int, running_bs: int, *, is_prefill: bool, is_dummy: bool
) -> bool:
    """Whether a step is the one-request ``ROWS``-row decode verify mono
    serves. Host metadata only: no tensor value is read."""
    return (
        not is_prefill
        and not is_dummy
        and int(running_bs) == 1
        and int(num_tokens) == ROWS
    )


def _build_verify_head(model, runner):
    """Build the Muse verify head (``MuseV2VerifyHead``) over ATOM's greedy
    verify picks on the model's LM head, or return None when there is no
    speculative verify step to serve or the Muse head refuses. Never returns
    the bare ``ArgmaxVerifyHead``: without the Muse head ATOM computes logits
    (with the model's output multiplier and tanh softcap)."""
    if runner is None:
        return None
    config = runner.config
    spec = config.speculative_config
    if spec is None or getattr(runner, "rejection_sampler", None) is None:
        return None
    from atom.model_engine.model_runner import max_schedulable_decode_bs
    from atom.model_ops.verify_head import ArgmaxVerifyHead
    from atom.model_ops.verify_ids import IdVerifiers

    lm_head = model.lm_head
    verifiers = IdVerifiers.from_spec(
        spec,
        runner.device,
        lambda: runner.forward_vars["temperatures"].gpu,
        lambda: runner.forward_vars["top_ps"].gpu,
    )
    max_num_tokens = verifiers.num_tokens_per_req * max_schedulable_decode_bs(
        config.max_num_seqs,
        config.max_num_batched_tokens,
        verifiers.num_tokens_per_req,
    )
    picks = ArgmaxVerifyHead(
        lm_head,
        verifiers,
        lambda: runner.forward_vars["input_ids"].gpu,
        max_num_tokens,
    )
    from atom.models.muse_spark.mono.v2.lm_head import MuseV2VerifyHead

    try:
        head = MuseV2VerifyHead(picks, max_num_tokens)
    except (MonoUnsupported, GateRefused) as why:
        logger.info("%s verify head not bound: %s", WHAT, why)
        return None
    for verifier in list(head.verifiers.verifiers_by_num_tokens.values()):
        head.next_ids_buffer(verifier)
    return head


class MonoDecodeModel(StepOverrideModel, nn.Module):
    """The loaded Muse model, with its one-request verify steps routed to
    mono.  ``StepOverrideModel``'s decode-step contract serves the whole
    prebuilt step (unified/clean graph replay + host-mirrored outputs), and
    every other forward passes through to the loaded model.

    ``counts``: the forwards this wrapper ran, by what it did with them
    (``routed:mono``, ``routed:original``, ``declined:<why>``). Only forwards
    that run Python are counted: a replayed graph runs none.
    ``last_route_was_mono``: whether the last forward was served by mono."""

    def __init__(
        self,
        model: nn.Module,
        drafter=None,
        metadata_builder=None,
    ) -> None:
        super().__init__()
        self.model = model
        self._metadata_builder = metadata_builder
        self._runner = None
        self._mono_rt = None
        self._verify_head_set = False
        self._verify_head_obj = None

        def _build_runner():
            from atom.models.muse_spark.mono.v2.runner import MuseV2Runner

            return MuseV2Runner(model, drafter, metadata_builder)

        self._mono = LazyRunner(_build_runner, WHAT)
        self.counts: Counter[str] = Counter()
        self._declines: set[str] = set()
        self.last_route_was_mono: bool = False
        # the decode graphs captured through this wrapper: (requests, query
        # rows) -> the line logged for it
        self.graphs: dict[tuple[int, int], str] = {}

    @property
    def verify_head(self):
        if not self._verify_head_set:
            self._verify_head_obj = _build_verify_head(self.model, self._runner)
            self._verify_head_set = True
        return self._verify_head_obj

    def bind_runner(self, runner) -> None:
        """``ModelRunner.__init__``: keep the runner this wrapper's step hooks
        use, and build the host runtime (unified step graphs, clean-step guard,
        mapped-ring outputs)."""
        from atom.models.muse_spark.mono.host.runtime import MuseHostRuntime

        self._runner = runner
        self._mono_rt = MuseHostRuntime(runner, self)

    def prepare_step(self, batch, forward_mode):
        rt = self._mono_rt
        if rt is None:
            return None
        return rt.prepare_step(batch, forward_mode)

    def step_override(self, input_ids, running_bs: int, batch):
        rt = self._mono_rt
        if rt is None:
            return None
        return rt.step_override(input_ids, int(running_bs), batch)

    def startup(self, input_ids, attn_metadata) -> None:
        rt = self._mono_rt
        if rt is not None:
            rt.startup(self, input_ids, attn_metadata)

    def route(self, forward_context, input_ids, intermediate_tensors, inputs_embeds):
        """None when this step is one request's ``ROWS``-row verify, else why
        mono does not take it. Reads host metadata only."""
        if intermediate_tensors is not None or inputs_embeds is not None:
            return "pipeline or embedding input"
        context = forward_context.context
        if context is None:
            return "no step context"
        if context.is_draft:
            return "draft pass"
        if forward_context.ubatch_slices is not None:
            return "TBO micro-batches"
        metadata = forward_context.attn_metadata
        if metadata is None or isinstance(metadata, dict):
            return "no attention metadata"
        if not is_supported_decode_step(
            int(metadata.max_seqlen_q),
            int(context.running_bs),
            is_prefill=context.is_prefill,
            is_dummy=context.is_dummy_run,
        ):
            return (
                f"not a one-request {ROWS}-row decode step "
                f"(bs={context.running_bs}, q={metadata.max_seqlen_q})"
            )
        if int(input_ids.numel()) != ROWS:
            return f"rows not {ROWS}"
        return None

    def _declined(self, why: str) -> None:
        """Said once per distinct reason: mono serving nothing and mono
        serving everything look the same from the outside."""
        if why not in self._declines:
            self._declines.add(why)
            logger.info("%s declined a step: %s", WHAT, why)

    def _graph_line(self, forward_context, why, served) -> None:
        """One line for each decode graph this wrapper is captured into: its
        bucket, whether it was routed, and the path the recording runs."""
        context = forward_context.context
        if (
            not forward_context.in_hipgraph
            or context is None
            or context.is_prefill
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        metadata = forward_context.attn_metadata
        max_seqlen_q = (
            0
            if metadata is None or isinstance(metadata, dict)
            else int(metadata.max_seqlen_q or 0)
        )
        key = (int(context.running_bs), max_seqlen_q)
        if key in self.graphs:
            return
        if why is not None:
            path, note = "original", why
        elif served:
            path, note = "mono", "runner"
        elif not self._mono.enabled:
            path, note = "original", "runner off"
        else:
            path, note = "original", "the runner did not take this step"
        routed = "no" if why is not None else "yes"
        line = f"bs={key[0]} q={key[1]} routed={routed} path={path} ({note})"
        self.graphs[key] = line
        logger.info("%s graph %s", WHAT, line)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds=None,
    ):
        forward_context = get_forward_context()
        why = self.route(
            forward_context, input_ids, intermediate_tensors, inputs_embeds
        )
        served = False
        if why is None:
            # collective: the runner and this step's kernels are built on
            # every rank, so only TP-uniform inputs reach here
            served = self._mono.ready(ROWS)
            self.counts["routed:mono" if served else "routed:original"] += 1
        else:
            self.counts[f"declined:{why}"] += 1
            self._declined(why)
        self.last_route_was_mono = served
        self._graph_line(forward_context, why, served)
        if served:
            return self._mono.runner.forward(input_ids, positions)
        return self._original(input_ids, positions, intermediate_tensors, inputs_embeds)

    def _original(self, input_ids, positions, intermediate_tensors, inputs_embeds):
        """The step on the loaded model, called as the runner calls it
        unwrapped."""
        if intermediate_tensors is None and inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "model":  # not yet set: never recurse into it
                raise
            return getattr(self.model, name)


def install_mono_decode(
    model: nn.Module, atom_config, drafter, *, metadata_builder=None
) -> nn.Module:
    """``model`` wrapped for Muse mono decode, or ``model`` itself when this
    deployment is one mono does not serve."""
    kernel_page = metadata_builder.block_size if metadata_builder is not None else None
    why = config_refusal(atom_config, kernel_page)
    if why is not None:
        logger.info("%s off: %s", WHAT, why)
        return model
    if drafter is not None:
        from atom.models.muse_spark.mono.draft.dispatch import install_mono_draft

        install_mono_draft(drafter, atom_config)
    logger.info("%s wrapper installed (TP%d)", WHAT, atom_config.tensor_parallel_size)
    return MonoDecodeModel(model, drafter, metadata_builder)
