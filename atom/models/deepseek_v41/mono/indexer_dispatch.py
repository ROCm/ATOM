# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native-layer indexer routing; importable without AITER or FlyDSL."""

from torch import nn

from atom.models.deepseek_v41.mono.decode_step import step_supported
from atom.mono.dsa_indexer.plan import WALK_ROWS
from atom.mono.plan.execution import BLOCKS
from atom.mono.runtime.route import LazyRunner
from atom.utils.forward_context import get_forward_context


class NativeDecodeModel(nn.Module):
    """Keep every layer native while exposing indexer ownership."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def uses_layer_mono(self, input_ids, inputs_embeds=None):
        return False

    def layer_width(self, rows):
        """No width runs the mono layers."""
        return False

    def forward(self, input_ids, positions, inputs_embeds=None):
        if inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def pieces_fit(rows):
    """A step past BLOCKS rows only where its FULL walk pieces (a request's
    rows, WALK_ROWS a piece) number fewer than BLOCKS: each needs a task of
    its own (``metadata._walk_tasks``)."""
    if rows < BLOCKS:
        return True
    ctx = get_forward_context()
    requests, max_q = ctx.context.running_bs, ctx.attn_metadata.step.max_q_len
    if not requests or not max_q:
        return False
    return min(rows, requests * -(-max_q // WALK_ROWS)) < BLOCKS


def graph_widths(config) -> list[int]:
    """The row counts of the decode graphs: each captured batch size times a
    request's rows (its draft tokens and one); a capture list given in rows
    (a whole number of requests) is taken as is too."""
    sizes = config.compilation_config.cudagraph_capture_sizes or []
    spec = config.speculative_config
    per = 1 + ((spec.num_speculative_tokens or 0) if spec is not None else 0)
    return sorted(
        {int(s) * per for s in sizes} | {int(s) for s in sizes if s % per == 0}
    )


class MonoIndexerModel(nn.Module):
    """``wrapped``'s decode forward with the standalone indexer serving the
    native layers' selecting layers (``BatchStep.indexer``) where it takes the
    step: ``plan`` its deployment (``indexer_plan.KeyPlan``, decided at
    install), ``workspace`` its buffers (``indexer_workspace``)."""

    def __init__(self, wrapped, raw, config, plan, workspace):
        super().__init__()
        self.model = wrapped
        self.plan = plan
        # the mono layers' widths run their own indexer: the outer hook never
        # takes one (``uses_layer_mono``), so they need no standalone build
        precompile = [
            w
            for w in graph_widths(config)
            if w <= plan.rows and not wrapped.layer_width(w)
        ]
        # every width's kernels, built and loaded in the background from now
        # on (``indexer_aot``); the indexer's creation builds any it misses
        preloader = None
        if precompile:
            from atom.models.deepseek_v41.mono.indexer_aot import preloader as aot

            preloader = aot(plan, precompile).start()

        def create():
            from aiter.dist.parallel_state import get_tp_group

            from atom.models.deepseek_v41.mono.indexer import MonoIndexer

            return MonoIndexer(
                raw,
                plan,
                # the creation's agreement and the precompile's shared
                # compiles over the TP group (every rank creates it at one
                # step); under DP attention none: the ranks reach their first
                # indexer step apart (a peer may be in the MoE's EP
                # collectives) and a rank's indexer is its own (world 1)
                None if plan.dpa else get_tp_group().cpu_group,
                workspace=workspace,
                precompile=precompile,
                preloader=preloader,
            )

        self._mono = LazyRunner(create, "V4.1 Mono indexer")

    def _native(self, input_ids, positions, inputs_embeds):
        if inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def forward(self, input_ids, positions, inputs_embeds=None):
        # The layer runner owns its standalone launch and buffers. Preparing
        # the native hook here would allocate and clear an unused second set.
        if self.model.uses_layer_mono(input_ids, inputs_embeds):
            return self.model(input_ids, positions)
        rows = input_ids.numel()
        if not (
            step_supported(rows, self.plan.rows, embeds=inputs_embeds is not None)
            and pieces_fit(rows)
            and self._mono.ready(rows)
        ):
            return self._native(input_ids, positions, inputs_embeds)
        md = get_forward_context().attn_metadata
        indexer = self._mono.runner
        indexer.begin_step(rows, md.cache, md.step, md.engram_embeddings)
        # this forward's selecting layers read it (``Attention._select``)
        md.step.indexer = indexer
        try:
            return self._native(input_ids, positions, inputs_embeds)
        finally:
            md.step.indexer = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)
