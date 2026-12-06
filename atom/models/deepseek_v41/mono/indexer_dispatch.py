# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Native-layer indexer routing; importable without AITER or FlyDSL."""

from torch import nn

from atom.models.deepseek_v41.mono.decode_step import step_supported
from atom.mono.dsa_indexer.paged.build import MAX_ROWS
from atom.mono.dsa_indexer.paged.plan import WALK_ROWS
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
    md, run = ctx.attn_metadata, getattr(ctx, "context", None)
    requests = getattr(run, "running_bs", None) if run is not None else None
    max_q = getattr(getattr(md, "step", None), "max_q_len", None)
    if not requests or not max_q:
        return False
    return min(rows, requests * -(-max_q // WALK_ROWS)) < BLOCKS


def graph_widths(config) -> list[int]:
    """The row counts of the decode graphs: each captured batch size times a
    request's rows (its draft tokens and one); a capture list given in rows
    (a whole number of requests) is taken as is too."""
    compilation = getattr(config, "compilation_config", None)
    sizes = getattr(compilation, "cudagraph_capture_sizes", None) or []
    spec = getattr(config, "speculative_config", None)
    per = 1 + (getattr(spec, "num_speculative_tokens", None) or 0)
    return sorted(
        {int(s) * per for s in sizes} | {int(s) for s in sizes if s % per == 0}
    )


class MonoIndexerModel(nn.Module):
    """Activate the native layer hook for one supported decode forward."""

    def __init__(self, wrapped, raw, config, *, workspace=None):
        super().__init__()
        self.model = wrapped

        # the mono layers' widths run their own indexer: the outer hook never
        # takes one (``uses_layer_mono``), so they need no standalone build
        layer_width = getattr(wrapped, "layer_width", None)
        precompile = [
            w for w in graph_widths(config) if layer_width is None or not layer_width(w)
        ]

        def create():
            from aiter.dist.parallel_state import get_dp_group, get_tp_group

            from atom.models.deepseek_v41.mono.indexer import MonoIndexer

            dp = config.enable_dp_attention
            return MonoIndexer(
                raw,
                config.max_model_len,
                config.index_cache_dtype == "fp4",
                config.index_cache_layout,
                # the group: the creation's agreement and the precompile's
                # shared compiles (every rank creates it at one step); under
                # DP attention a rank's indexer is its own (world 1) and
                # agrees nothing after the precompile
                get_tp_group().cpu_group,
                replicated=not dp,
                # under DP attention the TP group is the rank alone: the DP
                # ranks build the same binaries and share the compiles out
                share_group=get_dp_group().cpu_group if dp else None,
                workspace=workspace,
                precompile=precompile,
            )

        self._mono = LazyRunner(create, "V4.1 Mono indexer")
        for block in raw.layers:
            if block.attn.indexer is not None:
                block.attn.indexer._mono = self._mono

    def forward(self, input_ids, positions, inputs_embeds=None):
        # The layer runner owns its standalone launch and buffers. Preparing
        # the native hook here would allocate and clear an unused second set.
        if self.model.uses_layer_mono(input_ids, inputs_embeds):
            return self.model(input_ids, positions)
        active = (
            step_supported(input_ids, inputs_embeds, max_rows=MAX_ROWS)
            and pieces_fit(input_ids.numel())
            and self._mono.ready(input_ids.numel())
        )
        if active:
            md = get_forward_context().attn_metadata
            self._mono.runner.begin_step(input_ids.numel(), md.cache, md.step)
            self._mono.runner.engram_staged = md.engram_embeddings
            self._mono.runner.active = True
        try:
            if inputs_embeds is None:
                return self.model(input_ids, positions)
            return self.model(input_ids, positions, inputs_embeds=inputs_embeds)
        finally:
            if active:
                self._mono.runner.active = False
                self._mono.runner.engram_staged = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)
